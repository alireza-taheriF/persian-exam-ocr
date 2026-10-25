"""Pilot queue: 120 lines from each of the 5 chosen documents -> dataset/pilot_queue.jsonl (python -m labeling.pilot_queue)."""
import json
import random
from collections import defaultdict

from PIL import Image

from labeling.privacy import ROOT, _rows, assert_sendable

DOCS = ["جزوه_دست_نویس_حسابداری_پیشرفته_1", "جزوه_دست_نویس_حسابداری_پیشرفته_2", "جزوه_دست_نویس_حسابداری_بخش_عمومی",
        "اصول_تنظیم_و_کنترل_بودجه_دولت", "Summary_of_Yule"]


def main() -> None:
    gold_docs = {r["source_document"] for r in _rows("gold.jsonl")}
    by = defaultdict(list)
    for r in _rows("lines_v3.jsonl"):
        if r["source_document"] in DOCS and r["source_document"] not in gold_docs:
            w, h = Image.open(ROOT / r["image_path"]).size
            if w >= 250 and h >= 32 and 4 <= w / h <= 16:  # same fragment proxy as the label queue
                by[r["source_document"]].append(r)
    rng, rows = random.Random(1), []
    for d in DOCS:
        rows += rng.sample(by[d], 120)
    rng.shuffle(rows)
    for r in rows:
        assert_sendable(r)
    out = ROOT / "dataset" / "pilot_queue.jsonl"
    out.write_text("".join(json.dumps({k: r[k] for k in ("image_path", "source_document", "source_image", "line_index")}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "lines;", {d[-20:]: len(by[d]) for d in DOCS}, "eligible per document")


if __name__ == "__main__":
    main()
