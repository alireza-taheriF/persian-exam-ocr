"""Public multi-writer training data: <=10 DastKhat sentences per writer (CC-BY-4.0, huggingface.co/datasets/MrFarahmand/DastKhat).

    .venv/bin/python bakeoff/fetch_dastkhat_train.py
Excludes the 50 bake-off test images. Writes dataset/external/dastkhat/{images/,rows.jsonl}; split column is kept so the
DastKhat `test` split can serve as a second held-out test. Trailing «.» is stripped from the text (our lecture-note
lines are fragments; training on always-final periods would teach the model to invent them).
"""
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/MrFarahmand/DastKhat/resolve/main/"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / "external" / "dastkhat"
PER_WRITER = 10


PARTIAL = "--partial" in sys.argv


def main() -> None:
    meta = OUT / "metadata.csv"
    if not meta.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        for attempt in range(8):  # small file, flaky link: keep trying, then cache it
            try:
                meta.write_bytes(requests.get(BASE + "data/metadata.csv", timeout=180).content)
                break
            except requests.RequestException:
                if attempt == 7:
                    raise
                time.sleep(10)
    rows = list(csv.DictReader(meta.read_text(encoding="utf-8-sig").splitlines()))
    bake = {p.stem for p in (ROOT / "bakeoff" / "dastkhat_50" / "images").glob("*.jpg")}
    by = defaultdict(list)
    for r in rows:
        if f"dk_{int(r['sample_id']):06d}" not in bake:
            by[(r["participant_id"], r["split"])].append(r)
    rng, picked = random.Random(0), []
    for (_, split), lst in by.items():
        picked += rng.sample(lst, min(PER_WRITER, len(lst)))
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    out = []
    for r in picked:
        dst = OUT / "images" / f"dk_{int(r['sample_id']):06d}.jpg"
        if not dst.exists() and PARTIAL:
            continue  # --partial: only describe what is already on disk
        if not dst.exists():
            for attempt in range(5):  # the connection to huggingface.co is flaky from here
                try:
                    resp = requests.get(BASE + "data/" + r["file_name"], timeout=180)
                    resp.raise_for_status()
                    dst.write_bytes(resp.content)
                    break
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(5 * (attempt + 1))
        out.append({"image_path": str(dst.relative_to(ROOT)), "text": r["text"].strip().rstrip("."), "source_document": "dastkhat",
                    "page": r["participant_id"], "split": r["split"]})
    (OUT / "rows.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    import collections
    print(len(out), "rows;", dict(collections.Counter(x["split"] for x in out)), "|", len({x["page"] for x in out}), "writers")


if __name__ == "__main__":
    main()
