#!/usr/bin/env python3
"""
Run the upgraded local Qwen3-VL pipeline (fast preprocess + ruled-line inpainting +
fixed ruled margins + 196px line crops + offline visual-confusion corrector) on an
exam sheet and report exact Char Accuracy / Word Accuracy against ground truth.

Usage:
    .venv-qwen/bin/python scripts/eval_upgraded_sheet.py \
        --image docs/images/test_sheet_ewc.jpg \
        --gt eval/ewc_sheet_ground_truth.txt \
        --engine qwen3vl-fa
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from PIL import Image

from htr_eval.engines import load_engine
from pipeline.corrector import correct_lines_offline
from pipeline.normalizer import normalize_text
from pipeline.ocr import _fit_line_height, _is_loop
from pipeline.preprocess import enhance_page_rgb, remove_ruled_lines_rgb
from pipeline.ruled import find_ruled_lines
from training.eval.metrics import levenshtein


def _strip_line_nums(text: str) -> str:
    return re.sub(r"\b[0-9۰-۹]{1,2}\b", " ", text)


def score_page(ref: str, hyp: str) -> dict[str, float]:
    r = re.sub(r"\s+", " ", normalize_text(_strip_line_nums(ref))).strip()
    h = re.sub(r"\s+", " ", normalize_text(_strip_line_nums(hyp))).strip()
    cer = levenshtein(r, h) / max(1, len(r))
    rw, hw = r.split(), h.split()
    wer = levenshtein(rw, hw) / max(1, len(rw))
    return {
        "char_acc_pct": round(max(0.0, 1.0 - cer) * 100, 2),
        "word_acc_pct": round(max(0.0, 1.0 - wer) * 100, 2),
        "cer": round(cer, 4),
        "wer": round(wer, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate upgraded exam-ocr pipeline on one sheet.")
    ap.add_argument("--image", type=Path, default=Path("docs/images/test_sheet_ewc.jpg"))
    ap.add_argument("--gt", type=Path, default=None, help="Optional ground-truth text file for CER/WER scoring.")
    ap.add_argument("--engine", default="qwen3vl-fa", help="Engine name (qwen3vl-fa, qwen3vl-lora, etc.)")
    ap.add_argument("--inpaint-rules", action="store_true", default=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise SystemExit(f"Could not read image: {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    fast = enhance_page_rgb(rgb, mode="fast", inpaint_rules=False)
    boxes = find_ruled_lines(fast)
    if not boxes:
        raise SystemExit("No ruled lines found; run with Surya layout detector instead.")
    cleaned = remove_ruled_lines_rgb(fast) if args.inpaint_rules else fast
    pil = Image.fromarray(cleaned)

    engine = load_engine(args.engine)
    raw_lines: list[str] = []
    confs: list[float] = []
    for idx, box in enumerate(boxes, 1):
        crop = _fit_line_height(pil.crop(box))
        res = engine.recognize(crop)
        txt = res["text"].strip()
        conf = res.get("confidence")
        if conf is not None:
            confs.append(float(conf))
        if txt and not _is_loop(txt):
            raw_lines.append(txt)
        print(f"[{idx:02d}] (conf={conf}) {txt}")

    corrected = correct_lines_offline(raw_lines)
    elapsed = time.perf_counter() - t0
    full_text = "\n".join(corrected)

    print("\n--- SUMMARY ---")
    print(f"Lines: {len(boxes)} | Elapsed: {elapsed:.2f}s | Mean logprob: {round(sum(confs)/len(confs), 4) if confs else 'n/a'}")
    if args.gt and args.gt.exists():
        m = score_page(args.gt.read_text(encoding="utf-8"), full_text)
        print(f"Char Accuracy: {m['char_acc_pct']}% | Word Accuracy: {m['word_acc_pct']}% | CER: {m['cer']} | WER: {m['wer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
