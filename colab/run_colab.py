#!/usr/bin/env python3
"""Colab runner: score a vision model on the gold lines, and QLoRA-train it on our lines + public DastKhat.

    python run_colab.py eval  --model Qwen/Qwen3-VL-8B-Instruct --out /content/drive/MyDrive/exam-ocr/eval_qwen8b [--4bit]
    python run_colab.py train --model Qwen/Qwen3-VL-8B-Instruct --out .../lora_qwen8b --4bit --epochs 2
    python run_colab.py eval  --model Qwen/Qwen3-VL-8B-Instruct --adapter .../lora_qwen8b/best --out .../eval_lora_qwen8b --4bit

Lives next to data/ images/ code/ (made by colab/make_bundle.py). Gold is TEST ONLY: never trained on. Scores use the repo's
normalizer + metrics, so they match htr_eval.harness (strict WER and the punctuation-free "content" WER).
Training resumes from <out>/last after a Colab disconnect: just run the same command again.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))

from PIL import Image  # noqa: E402

from pipeline.normalizer import normalize_text  # noqa: E402
from training.eval.metrics import corpus_cer, corpus_wer  # noqa: E402

PROMPT = ("متن دست‌نویس فارسی داخل این تصویر را دقیقاً همان‌طور که نوشته شده رونویسی کن؛ املا و ارقام نویسنده را حفظ کن. "
          "فقط خود متن را بنویس. اگر خوانا نیست هیچ‌چیز ننویس.")
OWN_REPEAT = 2  # our lecture-note lines are the target domain: seen this many times per epoch
PUNCT = re.compile(r"[.،,؛;:!؟?«»()\[\]{}\-–—\"'…]")


def content(t: str) -> str:
    return " ".join(PUNCT.sub(" ", t.replace("‌", " ")).split())


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def fit(img: Image.Image, max_px: int) -> Image.Image:
    if img.width * img.height <= max_px:
        return img
    k = (max_px / (img.width * img.height)) ** 0.5
    return img.resize((round(img.width * k), round(img.height * k)), Image.Resampling.LANCZOS)


def load(model_id: str, adapter: str | None, four_bit: bool, trainable: bool = False):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    kw: dict = {}
    if four_bit and dev == "cuda":
        from transformers import BitsAndBytesConfig
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=torch.float16), "device_map": {"": 0}}
    dtype = torch.float16 if dev == "cuda" else (torch.bfloat16 if dev == "mps" else torch.float32)
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, **kw)
    if "quantization_config" not in kw:
        model = model.to(dev)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    print(f"loaded {model_id} on {dev}" + (" (4-bit)" if "quantization_config" in kw else ""), flush=True)
    return model, proc, dev


def transcribe(model, proc, dev, img: Image.Image, max_new: int = 128) -> str:
    import torch
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = proc(images=[img], text=[prompt], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def metrics(refs: list[str], hyps: list[str]) -> dict:
    refs_n, hyps_n = [normalize_text(r) for r in refs], [normalize_text(h) for h in hyps]
    wer = corpus_wer(refs_n, hyps_n)
    return {"cer": round(corpus_cer(refs_n, hyps_n), 4), "wer": round(wer, 4), "word_acc_pct": round(100 * (1 - wer), 2),
            "wer_content": round(corpus_wer([content(r) for r in refs_n], [content(h) for h in hyps_n]), 4)}


def score_lines(model, proc, dev, rows: list[dict], data: Path, max_px: int = 300_000) -> tuple[list[str], float]:
    preds, t0 = [], time.time()
    for i, r in enumerate(rows, 1):
        preds.append(transcribe(model, proc, dev, fit(Image.open(data / r["image"]).convert("RGB"), max_px)))
        if i % 20 == 0:
            print(f"  {i}/{len(rows)} lines", flush=True)
    return preds, (time.time() - t0) / max(1, len(rows))


def cmd_eval(a) -> None:
    data = Path(a.data)
    rows = read_jsonl(data / "data" / "gold.jsonl")[: a.limit or None]
    model, proc, dev = load(a.model, a.adapter, a.four_bit)
    preds, sec = score_lines(model, proc, dev, rows, data)
    res = {"model": a.model, "adapter": a.adapter, "lines": len(rows), "sec_per_line": round(sec, 2), **metrics([r["text"] for r in rows], preds)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "preds.jsonl").write_text("".join(json.dumps({"image": r["image"], "text": p}, ensure_ascii=False) + "\n" for r, p in zip(rows, preds)), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


def dastkhat(per_writer: int, exclude: set[str], data: Path) -> list[dict]:
    """Public multi-writer handwriting (CC-BY-4.0), <= per_writer sentences per writer, train/validation splits only."""
    from huggingface_hub import hf_hub_download, snapshot_download
    repo = "MrFarahmand/DastKhat"
    meta = hf_hub_download(repo, "data/metadata.csv", repo_type="dataset")
    by: dict[str, list[dict]] = {}
    for r in csv.DictReader(Path(meta).read_text(encoding="utf-8-sig").splitlines()):
        if r["split"] != "test" and f"dk_{int(r['sample_id']):06d}" not in exclude:
            by.setdefault(r["participant_id"], []).append(r)
    rng = random.Random(0)
    picked = [r for lst in by.values() for r in rng.sample(lst, min(per_writer, len(lst)))]
    root = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=["data/" + r["file_name"] for r in picked], local_dir=str(data / "dastkhat")))
    return [{"image": str((root / "data" / r["file_name"]).relative_to(data)), "text": r["text"].strip().rstrip("."), "page": r["participant_id"]}
            for r in picked if (root / "data" / r["file_name"]).exists()]


def encode(proc, img: Image.Image, answer: str) -> dict:
    """Chat-template tokens; loss only on the assistant's answer (everything up to the generation prompt is masked)."""
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    full = user + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    n_prompt = proc(images=[img], text=[proc.apply_chat_template(user, add_generation_prompt=True)], return_tensors="pt")["input_ids"].shape[1]
    batch = proc(images=[img], text=[proc.apply_chat_template(full)], return_tensors="pt")
    labels = batch["input_ids"].clone()
    labels[:, :n_prompt] = -100
    batch["labels"] = labels
    return batch


def cmd_train(a) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    own = read_jsonl(data / "data" / "own.jsonl")
    ext = dastkhat(a.dastkhat_per_writer, set(json.loads((data / "data" / "dastkhat_exclude.json").read_text())), data) if a.dastkhat_per_writer else []
    pages = sorted({r["page"] for r in own + ext}, key=lambda p: hashlib.sha1(p.encode()).hexdigest())
    val_pages = set(pages[: max(1, math.ceil(0.1 * len(pages)))])  # held out by page / writer, never gold
    train = [r for r in own if r["page"] not in val_pages for _ in range(OWN_REPEAT)] + [r for r in ext if r["page"] not in val_pages]
    val = [r for r in own + ext if r["page"] in val_pages]
    if a.limit:
        train, val = train[: a.limit], val[: max(2, a.limit // 4)]
    print(f"train {len(train)} samples ({len(own)} own lines x{OWN_REPEAT} + {len(ext)} DastKhat), val {len(val)} lines from {len(val_pages)} pages", flush=True)

    state_f, last = out / "state.json", out / "last"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"epoch": 1, "idx": 0, "best": None, "log": []}
    model, proc, dev = load(a.model, str(last) if last.exists() else None, a.four_bit, trainable=True)
    if not last.exists():
        if a.four_bit and dev == "cuda":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda") if dev == "cuda" else None
    t_start = time.time()
    for epoch in range(state["epoch"], a.epochs + 1):
        order = list(range(len(train)))
        random.Random(epoch).shuffle(order)
        model.train()
        total, n = 0.0, 0
        for step in range(state["idx"] if epoch == state["epoch"] else 0, len(order)):
            r = train[order[step]]
            img = fit(Image.open(data / r["image"]).convert("RGB"), 150_000)
            batch = encode(proc, img, r["text"]).to(model.device)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = model(**batch).loss / a.accum
            (scaler.scale(loss) if scaler else loss).backward()
            total, n = total + loss.item() * a.accum, n + 1
            if (step + 1) % a.accum == 0 or step + 1 == len(order):
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                (scaler.step(opt), scaler.update()) if scaler else opt.step()
                opt.zero_grad(set_to_none=True)
            if (step + 1) % a.save_every == 0:
                model.save_pretrained(last)
                state.update(epoch=epoch, idx=step + 1)
                state_f.write_text(json.dumps(state))
            if (time.time() - t_start) / 60 > a.max_minutes:
                model.save_pretrained(last)
                state.update(epoch=epoch, idx=step + 1)
                state_f.write_text(json.dumps(state))
                print("time cap reached: saved, run the same command again to continue", flush=True)
                return
            if a.mem_release and step % 8 == 0:
                gc.collect()
                torch.cuda.empty_cache() if dev == "cuda" else None
        model.eval()
        preds, _ = score_lines(model, proc, dev, val, data, max_px=150_000)
        cer = metrics([r["text"] for r in val], preds)["cer"]
        entry = {"epoch": epoch, "train_loss": round(total / max(1, n), 4), "val_cer": cer, "minutes": round((time.time() - t_start) / 60, 1)}
        state["log"].append(entry)
        print(json.dumps(entry), flush=True)
        model.save_pretrained(out / f"epoch{epoch}")
        if state["best"] is None or cer < state["best"]:
            state["best"] = cer
            model.save_pretrained(out / "best")
        state.update(epoch=epoch + 1, idx=0)
        model.save_pretrained(last)
        state_f.write_text(json.dumps(state))
        if len(state["log"]) > 1 and cer > state["log"][-2]["val_cer"]:
            print("validation CER got worse: stopping early; use the 'best' adapter", flush=True)
            break
    print("done. best val CER", state["best"], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("eval", "train"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default=str(HERE))
    ap.add_argument("--out", required=True)
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--dastkhat-per-writer", type=int, default=30)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--max-minutes", type=float, default=600)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only N lines")
    ap.add_argument("--mem-release", action="store_true")
    a = ap.parse_args()
    {"eval": cmd_eval, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
