#!/usr/bin/env python3
"""
Step 6b: Aligned Qwen3-VL-2B LoRA/QLoRA Fine-Tuning Pipeline with assistant-only loss masking.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.ocr import _fit_line_height
from pipeline.preprocess import enhance_page_rgb

DEFAULT_MODEL_ID = "mohajesmaeili/Qwen3-VL-2B-Persian-Arabic-Ocr-v1.0"
DEFAULT_PROMPT = "متن فارسی داخل این تصویر را عیناً رونویسی کن."


def prepare_aligned_crop(
    img: Image.Image,
    *,
    target_h: int = 196,
    max_px: int = 400_000,
    apply_preprocess: bool = True,
) -> Image.Image:
    img = img.convert("RGB")
    if apply_preprocess:
        arr = enhance_page_rgb(np.array(img), mode="fast", inpaint_rules=False)
        img = Image.fromarray(arr)
    img = _fit_line_height(img, min_h=128, target_h=target_h, max_scale=8.0)
    if img.width * img.height > max_px:
        k = (max_px / (img.width * img.height)) ** 0.5
        img = img.resize((max(32, round(img.width * k)), max(32, round(img.height * k))), Image.Resampling.LANCZOS)
    return img


def build_masked_labels(full_ids: list[int], prompt_len: int, pad_token_id: int | None) -> list[int]:
    labels = list(full_ids)
    for i in range(min(prompt_len, len(labels))):
        labels[i] = -100
    if pad_token_id is not None:
        for i, tok in enumerate(labels):
            if tok == pad_token_id:
                labels[i] = -100
    return labels


def train(args: argparse.Namespace) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    use_cuda = torch.cuda.is_available()
    bf16_ok = use_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if use_cuda else torch.float32)

    quant_cfg = None
    if args.qlora and use_cuda:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    print(f"Loading {args.model_id} (cuda={use_cuda}, qlora={bool(quant_cfg)})...")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        quantization_config=quant_cfg,
        device_map="auto" if use_cuda else None,
        dtype=compute_dtype,
    )
    processor = AutoProcessor.from_pretrained(args.model_id)

    if quant_cfg is not None:
        model = prepare_model_for_kbit_training(model)

    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    root = Path(args.data_root)
    rows: list[dict] = []
    for manifest in args.manifests:
        mp = Path(manifest) if Path(manifest).is_absolute() else (root / manifest)
        if not mp.exists():
            continue
        with open(mp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text", "")).strip()
                p_str = str(rec.get("image_path", rec.get("image", "")))
                img_p = Path(p_str) if Path(p_str).is_absolute() else (root / p_str)
                if txt and img_p.is_file():
                    rows.append({"image_path": str(img_p), "text": txt})

    if not rows:
        raise SystemExit("No valid training rows found. Check --data-root and --manifests.")
    print(f"Loaded {len(rows):,} verified training samples.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pad_id = processor.tokenizer.pad_token_id

    model.train()
    global_step = 0
    accum = 0
    loss_acc = 0.0
    t0 = time.time()

    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(rows)
        for idx, row in enumerate(rows):
            img = prepare_aligned_crop(
                Image.open(row["image_path"]),
                target_h=args.target_h,
                apply_preprocess=not args.no_preprocess,
            )
            prompt_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.prompt}]}]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": row["text"]}]}]

            prompt_str = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_str = processor.apply_chat_template(full_msgs, tokenize=False)

            prompt_inputs = processor(images=[img], text=[prompt_str], return_tensors="pt")
            prompt_len = int(prompt_inputs["input_ids"].shape[1])

            inputs = processor(images=[img], text=[full_str], return_tensors="pt").to(model.device)
            masked = build_masked_labels(inputs["input_ids"][0].tolist(), prompt_len, pad_id)
            inputs["labels"] = torch.tensor([masked], dtype=torch.long, device=model.device)

            loss = model(**inputs).loss / args.grad_accum
            loss.backward()
            loss_acc += float(loss.item())
            accum += 1

            if accum == args.grad_accum or (idx + 1) == len(rows):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                accum = 0
                if global_step % args.log_every == 0:
                    speed = (global_step * args.grad_accum) / max(1.0, time.time() - t0)
                    print(f"step={global_step} epoch={epoch+1}/{args.epochs} loss={loss_acc * args.grad_accum:.4f} ({speed:.1f} samples/s)")
                    loss_acc = 0.0

    adapter_out = out_dir / "qwen3vl-fa-lora-v3"
    model.save_pretrained(adapter_out)
    processor.save_pretrained(adapter_out)
    print(f"Saved aligned LoRA adapter -> {adapter_out}")

    if args.merge_output and not args.qlora:
        merged = model.merge_and_unload()
        args.merge_output.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(args.merge_output, safe_serialization=True)
        processor.save_pretrained(args.merge_output)
        print(f"Saved merged HF model for GGUF export -> {args.merge_output}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Aligned Qwen3-VL-2B LoRA trainer with assistant-only loss masking.")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--data-root", default=".")
    ap.add_argument(
        "--manifests",
        nargs="+",
        default=[
            "dataset/train.jsonl",
            "dataset/train_v3.jsonl",
            "dataset/synthetic_exam/train.jsonl",
            "dataset/external/hw_lines/train.jsonl",
        ],
    )
    ap.add_argument("--output-dir", default="outputs/qwen3vl_lora_v3")
    ap.add_argument("--merge-output", type=Path, default=None)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--target-h", type=int, default=196)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--learning-rate", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--no-preprocess", action="store_true")
    args = ap.parse_args()
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
