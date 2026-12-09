#!/usr/bin/env python3
"""
Step 6a: Generate realistic synthetic Persian handwritten exam lines aligned with
the exact inference preprocessing pipeline (``enhance_page_rgb`` + target height 196 px).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pipeline.ocr import _fit_line_height
from pipeline.preprocess import enhance_page_rgb


def _shape_persian(text: str) -> str:
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(text))
    except ImportError:
        return text


def _make_ruled_paper(w: int, h: int, rng: random.Random) -> np.ndarray:
    base_val = rng.randint(232, 248)
    paper = np.full((h, w, 3), (base_val, base_val, max(220, base_val - rng.randint(0, 6))), dtype=np.uint8)
    noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0, 2.5, paper.shape)
    paper = np.clip(paper.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.75:
        rule_y = int(h * rng.uniform(0.68, 0.82))
        rule_color = (rng.randint(185, 215), rng.randint(195, 222), rng.randint(215, 238))
        cv2.line(paper, (0, rule_y), (w, rule_y), rule_color, thickness=rng.choice([1, 2]))

    if rng.random() < 0.65:
        gx = np.linspace(rng.uniform(0.78, 1.0), rng.uniform(0.82, 1.05), w, dtype=np.float32)
        gy = np.linspace(rng.uniform(0.88, 1.0), rng.uniform(0.88, 1.0), h, dtype=np.float32)
        grad = np.outer(gy, gx)[:, :, None]
        paper = np.clip(paper.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    return paper


def render_synthetic_line(
    text: str,
    font_path: Path,
    rng: random.Random,
    *,
    target_h: int = 196,
    apply_pipeline_preprocess: bool = True,
) -> Image.Image:
    font_size = rng.randint(36, 56)
    font = ImageFont.truetype(str(font_path), font_size)
    visual_text = _shape_persian(text)

    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    bbox = dummy.textbbox((0, 0), visual_text, font=font)
    tw, th = max(32, bbox[2] - bbox[0]), max(24, bbox[3] - bbox[1])

    pad_x = rng.randint(24, 48)
    pad_y = rng.randint(22, 40)
    w, h = tw + 2 * pad_x, th + 2 * pad_y

    paper = _make_ruled_paper(w, h, rng)
    pil = Image.fromarray(paper)
    draw = ImageDraw.Draw(pil)

    ink_palette = [(22, 32, 85), (18, 22, 30), (35, 55, 130), (40, 42, 48)]
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), visual_text, fill=rng.choice(ink_palette), font=font)

    arr = np.array(pil)
    angle = rng.uniform(-2.2, 2.2)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    arr = cv2.warpAffine(arr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    if rng.random() < 0.45:
        arr = cv2.GaussianBlur(arr, (3, 3), rng.uniform(0.3, 0.8))

    if apply_pipeline_preprocess:
        arr = enhance_page_rgb(arr, mode="fast", inpaint_rules=False)

    return _fit_line_height(Image.fromarray(arr), min_h=target_h, target_h=target_h, max_scale=8.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic Persian handwritten exam lines for LoRA fine-tuning.")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--fonts-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("dataset/synthetic_exam"))
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--target-h", type=int, default=196)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    fonts = sorted(list(args.fonts_dir.glob("*.ttf")) + list(args.fonts_dir.glob("*.otf")))
    if not fonts:
        raise SystemExit(f"No .ttf/.otf fonts found in {args.fonts_dir}")

    lines = [l.strip() for l in args.corpus.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        raise SystemExit(f"No text lines found in {args.corpus}")

    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "train.jsonl"

    rng = random.Random(args.seed)
    with open(manifest, "w", encoding="utf-8") as mf:
        for i in range(args.count):
            txt = rng.choice(lines)
            im = render_synthetic_line(txt, rng.choice(fonts), rng, target_h=args.target_h)
            rel_path = Path("images") / f"syn_{i:06d}.png"
            im.save(args.out_dir / rel_path)
            mf.write(json.dumps({"image_path": str((args.out_dir / rel_path)), "text": txt}, ensure_ascii=False) + "\n")

    print(f"Generated {args.count} aligned synthetic exam lines -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
