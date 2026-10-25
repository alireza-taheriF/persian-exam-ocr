"""Round B of the pilot: draw a big candidate pool from the 3 Persian handwritten notes, keep only crops a cheap local
recognizer (Kraken, CPU) reads as mostly Persian, then pick 100 per document.

    .venv/bin/python -m labeling.pool_b draw     # -> dataset/pool_b.jsonl   (then run Kraken on it, see below)
    .venv/bin/python -m labeling.pool_b pick     # -> dataset/pilot_queue_b.jsonl
"""
import json
import random
import re
import sys
from collections import defaultdict

from PIL import Image

from labeling.privacy import ROOT, _rows, assert_sendable

DOCS = ["جزوه_دست_نویس_حسابداری_پیشرفته_1", "جزوه_دست_نویس_حسابداری_پیشرفته_2", "جزوه_دست_نویس_حسابداری_بخش_عمومی"]
KRAKEN_CACHE = ROOT / "htr_eval" / "cache" / "pool_b.kraken-ppocrv6.jsonl"


def draw() -> None:
    gold = {r["source_document"] for r in _rows("gold.jsonl")}
    seen = {r["image_path"] for r in _rows("pilot_queue.jsonl")} | {r["image_path"] for r in _rows("label_queue.jsonl")}
    by = defaultdict(list)
    for r in _rows("lines_v3.jsonl"):
        if r["source_document"] in DOCS and r["source_document"] not in gold and r["image_path"] not in seen:
            w, h = Image.open(ROOT / r["image_path"]).size
            if w >= 250 and h >= 32 and 4 <= w / h <= 16:
                by[r["source_document"]].append(r)
    rng, rows = random.Random(2), []
    for d in DOCS:
        rows += rng.sample(by[d], 500)
    for r in rows:
        assert_sendable(r)
    (ROOT / "dataset" / "pool_b.jsonl").write_text("".join(json.dumps({k: r[k] for k in ("image_path", "source_document", "source_image", "line_index")}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "candidates")


def pick() -> None:
    pool = {r["image_path"]: r for r in _rows("pool_b.jsonl")}
    P = re.compile(r"[؀-ۿ]")
    ok = defaultdict(list)
    for l in KRAKEN_CACHE.read_text(encoding="utf-8").splitlines():
        k = json.loads(l)
        t = k.get("text") or ""
        letters = re.findall(r"[A-Za-z؀-ۿ]", t)
        if len(P.findall(t)) >= 4 and len(P.findall(t)) / max(1, len(letters)) >= 0.6:
            ok[pool[k["image_path"]]["source_document"]].append(pool[k["image_path"]])
    rng, rows = random.Random(3), []
    for d in DOCS:
        print(d[-20:], "pass the Kraken filter:", len(ok[d]), "of 500")
        rows += rng.sample(ok[d], min(100, len(ok[d])))
    rng.shuffle(rows)
    (ROOT / "dataset" / "pilot_queue_b.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "lines -> dataset/pilot_queue_b.jsonl")


if __name__ == "__main__":
    {"draw": draw, "pick": pick}[sys.argv[1]]()
