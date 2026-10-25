"""Store Claude's transcriptions: python -m labeling.claude_labels <montage_dir> <sheet> '<json list of strings>'
One string per numbered crop ("" = unreadable or a fragment). Appends to dataset/claude_labels.jsonl (provenance: claude vision read)."""
import json
import sys
import time
from pathlib import Path

from labeling.privacy import ROOT, assert_sendable

OUT = ROOT / "dataset" / "claude_labels.jsonl"


def main(mdir: str, sheet: str, texts_json: str) -> None:
    items = json.loads((Path(mdir) / "index.json").read_text())[sheet]
    texts = json.loads(texts_json)
    assert len(items) == len(texts), f"{sheet}: {len(items)} crops but {len(texts)} texts"
    q = {json.loads(l)["image_path"]: json.loads(l) for l in (ROOT / "dataset" / "pilot_queue.jsonl").read_text(encoding="utf-8").splitlines()}
    done = {json.loads(l)["image_path"] for l in OUT.read_text(encoding="utf-8").splitlines()} if OUT.exists() else set()
    with OUT.open("a", encoding="utf-8") as f:
        for it, t in zip(items, texts):
            if it["image_path"] in done:
                continue
            row = q[it["image_path"]]
            assert_sendable(row)
            f.write(json.dumps({"image_path": it["image_path"], "source_document": row["source_document"], "text": t.strip(),
                                "legible": bool(t.strip()), "labeler": "claude-vision-read", "ts": int(time.time())}, ensure_ascii=False) + "\n")
    print(f"{sheet}: {len(texts)} saved; total {sum(1 for _ in OUT.open(encoding='utf-8'))}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
