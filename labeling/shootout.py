"""Gold shoot-out for Gemini labeling. Gold is a TEST set here: nothing is trained on it.

    .venv/bin/python -m labeling.shootout --model gemini-3.8-flash --set subset --variants A,B,S
    .venv/bin/python -m labeling.shootout --model gemini-3.8-flash --set full --variants S
Variants: A = line crop alone; B = page with a thin red box around the line; S = four line crops per request.
Requests are gated (privacy allowlist), rate limited, and cached under labeling/cache/ (resume = re-run).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from htr_eval.harness import load_jsonl, load_truth, score, subset_pages
from labeling.gemini import PROMPT_CROP, PROMPT_PAGE, PROMPT_STACK, Gemini, page_with_box, png_bytes
from labeling.privacy import ROOT, sent_count
from PIL import Image

GOLD = ROOT / "dataset" / "gold.jsonl"


def rows_for(which: str) -> list[dict]:
    """subset = the fixed 48 scorable lines (--subset-pages 20); full = all 240 gold crops (empties = illegible)."""
    bbox = {r["image_path"]: r["bbox"] for r in load_jsonl(ROOT / "dataset" / "lines_v3.jsonl")}
    if which == "subset":
        keep = {r["image_path"] for r in subset_pages(load_truth(GOLD), 20)}
        gold = [r for r in load_jsonl(GOLD) if r["image_path"] in keep]
    else:
        gold = load_jsonl(GOLD)
    return [{**r, "bbox": bbox[r["image_path"]]} for r in gold]


def run(g: Gemini, rows: list[dict], variant: str, tag: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if variant == "S":
        for i in range(0, len(rows), 4):
            chunk = rows[i:i + 4]
            imgs = [png_bytes(Image.open(ROOT / r["image_path"])) for r in chunk]
            out.update({r["image_path"]: rec for r, rec in zip(chunk, g.label_many(chunk, imgs, PROMPT_STACK, f"{variant}{tag}"))})
    else:
        for r in rows:
            img = png_bytes(Image.open(ROOT / r["image_path"])) if variant == "A" else png_bytes(page_with_box(r["source_image"], r["bbox"]))
            out[r["image_path"]] = g.label(r, img, PROMPT_CROP if variant == "A" else PROMPT_PAGE, f"{variant}{tag}")
    return out


def report(name: str, rows: list[dict], recs: dict[str, dict]) -> str:
    scorable = [r for r in rows if r["text"].strip()]
    truth = load_truth(GOLD)
    truth = [t for t in truth if t["image_path"] in {r["image_path"] for r in scorable}]
    s = score(truth, {p: (r["text"] if r["legible"] else "") for p, r in recs.items()})
    empties = [r for r in rows if not r["text"].strip()]
    flag = ""
    if empties:  # positive class = "illegible": gold empty vs Gemini legible:false
        tp = sum(not recs[r["image_path"]]["legible"] for r in empties)
        fp = sum(not recs[r["image_path"]]["legible"] for r in scorable)
        flag = f"{tp / (tp + fp):.2f} / {tp / len(empties):.2f}" if tp + fp else "- / 0.00"
    secs = [r.get("request_seconds", r["seconds"]) for r in recs.values()]
    nreq = sum(1 / r.get("stacked", 1) for r in recs.values())
    cl = sum(r["complete_line"] for r in recs.values()) / len(recs)
    return (f"| {name} | {len(truth)} | {s['cer']:.4f} | {s['wer']:.4f} | {s['wer_content']:.4f} | {s['word_accuracy_pct']:.1f}% | {flag or 'n/a'} | "
            f"{cl:.0%} | {sum(secs) / len(secs):.1f} | {round(nreq)} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", choices=("subset", "full"), default="subset")
    ap.add_argument("--variants", default="A,B,S")
    a = ap.parse_args()
    rows, g, lines = rows_for(a.set), Gemini(a.model), []
    for v in a.variants.split(","):
        try:
            lines.append(report(f"{a.model} / {v} ({a.set})", rows, run(g, rows, v, "" if a.set == "subset" else ".full")))
        except Exception as e:  # daily quota or hard error: stop cleanly, caches resume
            print(f"stopped in variant {v}: {type(e).__name__}: {str(e)[:300]}")
            break
    print("| setup | scorable lines | CER | WER strict | WER content | word acc | illegible-flag P / R | complete_line | s/request | requests |\n|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(lines))
    print(f"images sent in total (log): {sent_count()}")


if __name__ == "__main__":
    main()
