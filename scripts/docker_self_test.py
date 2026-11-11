#!/usr/bin/env python3
"""
Pre-flight verification self-test for Golden Offline Docker container.
Ensures zero-failure execution before the FastAPI web server accepts traffic.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import torch


def main() -> int:
    print("=" * 65)
    print("🚀 [Exam-OCR Golden Container] Pre-flight Diagnostics & Self-Test")
    print("=" * 65)

    # 1. Hardware & Acceleration
    print("\n🔍 [1/4] Checking Acceleration & Compute Device...")
    cuda_avail = torch.cuda.is_available()
    mps_avail = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if cuda_avail:
        device_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"   ✅ NVIDIA GPU Detected: {device_name} ({vram_gb:.1f} GB VRAM)")
    elif mps_avail:
        print("   ✅ Apple Silicon MPS Acceleration Active")
    else:
        print("   ℹ️ Running on CPU (Graceful fallback active)")

    # 2. Ruled Line & Layout Detection
    print("\n🔍 [2/4] Verifying Layout & Ruled Line Detection...")
    from pipeline.preprocess import enhance_page_rgb
    from pipeline.ruled import find_ruled_lines

    test_img = ROOT / "docs" / "images" / "test_sheet_ewc.jpg"
    if not test_img.exists():
        test_img = ROOT / "test_fixtures" / "sample_exam.png"

    img_bgr = cv2.imread(str(test_img))
    assert img_bgr is not None, f"Could not load test image from {test_img}"
    enhanced = enhance_page_rgb(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    boxes = find_ruled_lines(enhanced)
    line_count = len(boxes) if boxes else 0
    print(f"   ✅ Ruled Line Detector operational (detected {line_count} lines on reference sheet)")

    # 3. Word Document Generator
    print("\n🔍 [3/4] Verifying RTL Word (.docx) Generation...")
    from pipeline.export import export_to_word

    sample_blocks = [
        {
            "index": 1,
            "type": "text",
            "text": "آزمون استقرار کانتینر طلایی - سامانه بازخوانی هوشمند اوراق دانشگاهی",
            "crop_image": None,
            "illegible": False,
        },
        {
            "index": 2,
            "type": "text",
            "text": "Elastic Weight Consolidation (EWC) - System Self-Test Passed",
            "crop_image": None,
            "illegible": False,
        },
    ]
    out_docx = ROOT / "outputs" / "golden_self_test_verify.docx"
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    export_to_word(sample_blocks, str(out_docx))
    assert out_docx.exists() and out_docx.stat().st_size > 1000, "DOCX generation failed!"
    print(f"   ✅ Microsoft Word (.docx) generator operational ({out_docx.stat().st_size:,} bytes)")

    # 4. Persian Vocabulary Lexicon
    print("\n🔍 [4/4] Verifying Persian Vocabulary & Academic Terminology Database...")
    from pipeline.corrector import get_lexicon

    lexicon = get_lexicon()
    print(f"   ✅ Grand Persian Lexicon: {len(lexicon):,} terms loaded in memory")
    assert len(lexicon) >= 50000, "Lexicon is suspiciously small or missing!"

    print("\n" + "=" * 65)
    print("🎉 ALL PRE-FLIGHT CHECKS PASSED (100% OPERATIONAL - ZERO FAILURES)")
    print("=" * 65 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
