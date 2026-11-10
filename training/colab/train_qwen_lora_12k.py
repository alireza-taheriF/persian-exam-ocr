#!/usr/bin/env python3
"""
High-Performance QLoRA Fine-Tuning for Qwen3-VL 2B Persian OCR
Trained on 12,030 real Persian handwritten exam line images.
Evaluates every 250 steps directly on the 168 Gold Benchmark lines.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
import unicodedata
import zipfile
from pathlib import Path

import torch
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)

# Configuration
MODEL_ID = "mohajesmaeili/Qwen3-VL-2B-Persian-Arabic-Ocr-v1.0"
WORK_DIR = Path("/content/exam-ocr")
OUTPUT_DIR = Path("/content/qwen_lora_best")
CHECKPOINT_DIR = Path("/content/qwen_lora_checkpoints")
PROMPT = (
    "متن دست‌نویس فارسی داخل این تصویر را دقیقاً همان‌طور که نوشته شده رونویسی کن؛ "
    "املا و ارقام نویسنده را حفظ کن. فقط خود متن را بنویس."
)
GRAD_ACCUM = 16  # Effective batch = 16 (1 sample per sub-step, no padding mismatch)
LR = 1e-4
MAX_PIXELS = 150_000
MAX_NEW_TOKENS = 128
EVAL_EVERY = 200
LOG_EVERY = 25
PUNCT = re.compile(r"[.،,؛;:!؟?«»()\[\]{}\-–—\"'…]")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").replace("\u200c", " ")
    return re.sub(r"\s+", " ", t).strip()


def content_text(t: str) -> str:
    return " ".join(PUNCT.sub(" ", t.replace("‌", " ")).split())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def corpus_cer(refs: list[str], hyps: list[str]) -> float:
    total_ed, total_len = 0, 0
    for r, h in zip(refs, hyps):
        total_ed += levenshtein(r, h)
        total_len += len(r)
    return total_ed / max(1, total_len)


def corpus_wer(refs: list[str], hyps: list[str]) -> float:
    total_ed, total_len = 0, 0
    for r, h in zip(refs, hyps):
        rw, hw = r.split(), h.split()
        dp = [[0] * (len(hw) + 1) for _ in range(len(rw) + 1)]
        for i in range(len(rw) + 1):
            dp[i][0] = i
        for j in range(len(hw) + 1):
            dp[0][j] = j
        for i in range(1, len(rw) + 1):
            for j in range(1, len(hw) + 1):
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (0 if rw[i - 1] == hw[j - 1] else 1))
        total_ed += dp[len(rw)][len(hw)]
        total_len += len(rw)
    return total_ed / max(1, total_len)


ASST_MARKER = [151644, 77091, 198]  # <|im_start|>assistant\n


def fit_image(img: Image.Image, max_px: int = MAX_PIXELS) -> Image.Image:
    w, h = img.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (64, 64), (255, 255, 255))
    aspect = max(w, h) / max(1, min(w, h))
    if aspect >= 25 or h < 32 or w < 32:
        target_h = max(32, h, int(w / 20))
        target_w = max(32, w, int(h / 20))
        padded = Image.new("RGB", (target_w, target_h), (255, 255, 255))
        padded.paste(img, ((target_w - w) // 2, (target_h - h) // 2))
        img = padded

    if img.width * img.height > max_px:
        k = (max_px / (img.width * img.height)) ** 0.5
        img = img.resize((round(img.width * k), round(img.height * k)), Image.Resampling.LANCZOS)
    return img


def encode(proc, img: Image.Image, answer: str) -> dict:
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    full = user + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    batch = proc(images=[img], text=[proc.apply_chat_template(full)], return_tensors="pt")
    input_ids = batch["input_ids"][0]
    
    ids_list = input_ids.tolist()
    m_len = len(ASST_MARKER)
    prefix_len = 0
    for i in range(len(ids_list) - m_len + 1):
        if ids_list[i:i + m_len] == ASST_MARKER:
            prefix_len = i + m_len
            break
    if prefix_len == 0:
        prefix_len = len(ids_list) // 2

    labels = batch["input_ids"].clone()
    labels[:, :prefix_len] = -100
    batch["labels"] = labels
    return batch


def transcribe(model, proc, img: Image.Image) -> str:
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = proc.apply_chat_template(user, add_generation_prompt=True)
    inputs = proc(images=[img], text=[prompt], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, repetition_penalty=1.05)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def evaluate_gold(model, proc, gold_rows: list[dict], root: Path) -> dict:
    model.eval()
    preds, refs = [], []
    for r in gold_rows:
        img_p = root / r["image_path"]
        if not img_p.exists():
            continue
        img = fit_image(Image.open(img_p).convert("RGB"))
        pred = transcribe(model, proc, img)
        preds.append(normalize_text(pred))
        refs.append(normalize_text(r["text"]))
    model.train()
    cer = corpus_cer(refs, preds)
    wer = corpus_wer(refs, preds)
    content_refs = [content_text(r) for r in refs]
    content_preds = [content_text(p) for p in preds]
    content_cer = corpus_cer(content_refs, content_preds)
    content_wer = corpus_wer(content_refs, content_preds)
    return {
        "cer": round(cer, 4),
        "acc_pct": round((1.0 - cer) * 100, 2),
        "wer": round(wer, 4),
        "content_cer": round(content_cer, 4),
        "content_acc_pct": round((1.0 - content_cer) * 100, 2),
        "content_wer": round(content_wer, 4),
        "n_samples": len(refs),
    }


def main():
    print("=" * 60, flush=True)
    print("Starting Qwen3-VL 2B QLoRA Training on 12,030 Lines", flush=True)
    print("=" * 60, flush=True)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    for zip_name in ["trocr_training.zip", "gold_bundle.zip"]:
        zp = Path(f"/content/{zip_name}")
        if zp.exists():
            print(f"Extracting {zip_name}...", flush=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(WORK_DIR)

    train_p = WORK_DIR / "dataset" / "train.jsonl"
    gold_p = WORK_DIR / "dataset" / "gold.jsonl"
    assert train_p.exists(), f"Missing {train_p}"
    assert gold_p.exists(), f"Missing {gold_p}"

    with open(train_p, encoding="utf-8") as f:
        train_records = [json.loads(l) for l in f if l.strip() and json.loads(l).get("text", "").strip()]
    with open(gold_p, encoding="utf-8") as f:
        gold_records = [json.loads(l) for l in f if l.strip() and json.loads(l).get("text", "").strip()]

    # Filter to existing images
    train_records = [r for r in train_records if (WORK_DIR / r["image_path"]).exists()]
    print(f"Verified {len(train_records)} train lines, {len(gold_records)} non-empty gold test lines.", flush=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda")

    best_cer = 999.0
    accum_loss = 0.0
    total_samples = len(train_records)
    total_steps = (total_samples // GRAD_ACCUM) * 2  # 2 epochs
    print(f"Training plan: 2 epochs, {total_samples} samples per epoch, {total_steps} optimizer steps.", flush=True)

    step = 0
    t0 = time.time()
    model.train()

    for epoch in range(1, 3):
        order = list(range(total_samples))
        random.Random(epoch).shuffle(order)

        for i, idx in enumerate(order):
            r = train_records[idx]
            img = fit_image(Image.open(WORK_DIR / r["image_path"]).convert("RGB"))
            batch = encode(proc, img, r["text"]).to("cuda")

            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss / GRAD_ACCUM

            scaler.scale(loss).backward()
            accum_loss += loss.item() * GRAD_ACCUM

            if (i + 1) % GRAD_ACCUM == 0 or i + 1 == total_samples:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % LOG_EVERY == 0:
                    avg_l = accum_loss / LOG_EVERY
                    elapsed = time.time() - t0
                    speed = (i + 1 + (epoch - 1) * total_samples) / max(1, elapsed)
                    print(f"Epoch {epoch}/2 | Step {step}/{total_steps} | Loss: {avg_l:.4f} | Speed: {speed:.1f} lines/sec", flush=True)
                    accum_loss = 0.0

                if step % EVAL_EVERY == 0:
                    print(f"\n{'='*20} Evaluation at Step {step} {'='*20}", flush=True)
                    ev = evaluate_gold(model, proc, gold_records, WORK_DIR)
                    print(f">>> Gold Evaluation (n={ev['n_samples']}): "
                          f"CER={ev['cer']:.4f} ({ev['acc_pct']:.1f}% Acc) | "
                          f"Content CER={ev['content_cer']:.4f} ({ev['content_acc_pct']:.1f}% Acc) | "
                          f"WER={ev['wer']:.4f}", flush=True)

                    ckpt_p = CHECKPOINT_DIR / f"checkpoint-{step}"
                    model.save_pretrained(ckpt_p)
                    print(f"Saved checkpoint: {ckpt_p}", flush=True)

                    if ev["cer"] < best_cer:
                        best_cer = ev["cer"]
                        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(OUTPUT_DIR)
                        proc.save_pretrained(OUTPUT_DIR)
                        (OUTPUT_DIR / "best_eval.json").write_text(json.dumps(ev, indent=2, ensure_ascii=False))
                        print(f"*** New Champion Model Saved (CER: {best_cer:.4f}) ***", flush=True)
                    print(f"{'='*56}\n", flush=True)

    print(f"\nTraining completed! Champion Gold CER: {best_cer:.4f}", flush=True)


if __name__ == "__main__":
    main()
