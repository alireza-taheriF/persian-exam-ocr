#!/usr/bin/env python3
"""
Step 2: Merge the Persian exam LoRA adapter into Qwen3-VL-2B and print the GGUF
conversion + quantization commands for fast CPU inference with llama.cpp.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def merge_lora(base_model: str, adapter_dir: Path, merged_dir: Path, dtype_str: str = "float16") -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    print(f"[1/3] Loading base model {base_model} ({dtype_str})...")
    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=dtype_map[dtype_str], device_map="cpu")
    processor = AutoProcessor.from_pretrained(base_model)

    print(f"[2/3] Merging LoRA adapter from {adapter_dir}...")
    merged = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"[3/3] Saving merged HuggingFace model to {merged_dir}...")
    merged.save_pretrained(merged_dir, safe_serialization=True)
    processor.save_pretrained(merged_dir)
    return merged_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge Qwen3-VL LoRA adapter for GGUF CPU deployment.")
    ap.add_argument("--base-model", default="mohajesmaeili/Qwen3-VL-2B-Persian-Arabic-Ocr-v1.0")
    ap.add_argument("--adapter", type=Path, default=Path("htr_eval/lora/best"))
    ap.add_argument("--merged-dir", type=Path, default=Path("models/qwen3vl-2b-fa-lora-merged"))
    ap.add_argument("--gguf-dir", type=Path, default=Path("models/gguf"))
    ap.add_argument("--quant", default="Q6_K", choices=["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"])
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run:
        if not args.adapter.exists():
            raise SystemExit(f"LoRA adapter directory not found: {args.adapter}")
        merge_lora(args.base_model, args.adapter, args.merged_dir, dtype_str=args.dtype)

    args.gguf_dir.mkdir(parents=True, exist_ok=True)
    f16 = args.gguf_dir / "qwen3-vl-2b-fa-lora-f16.gguf"
    mmproj = args.gguf_dir / "qwen3-vl-2b-fa-lora-mmproj-f16.gguf"
    qfile = args.gguf_dir / f"qwen3-vl-2b-fa-lora-{args.quant.lower()}.gguf"
    print("\nNext, convert and quantize with llama.cpp:")
    print(f"  python3 ~/llama.cpp/convert_hf_to_gguf.py {args.merged_dir} --outfile {f16} --outtype f16")
    print(f"  python3 ~/llama.cpp/convert_hf_to_gguf.py {args.merged_dir} --mmproj --outfile {mmproj} --outtype f16")
    print(f"  llama-quantize {f16} {qfile} {args.quant}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
