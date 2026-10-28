"""Build colab_bundle.zip for Google Colab: our labelled lines, the gold test set, and the scoring code.

    .venv/bin/python colab/make_bundle.py            # -> colab_bundle.zip (a few MB)
Contents: data/own.jsonl (training lines from allowlisted documents: human + Claude-read labels, human wins on overlap),
data/gold.jsonl (the 168 scorable gold lines, TEST ONLY), images/, code/ (the repo's normalizer + metrics, so the Colab
score equals htr_eval.harness). Every image passes labeling.privacy.assert_sendable. Private review sessions
(dataset/review_labels.jsonl: your own notebook photos) are NOT included unless --include-review.
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a script: repo root on the path

from htr_eval.harness import DEFAULT_TRUTH, ROOT, load_truth  # noqa: E402
from htr_eval.lora_train import load_data  # noqa: E402
from labeling.privacy import assert_sendable  # noqa: E402

OUT = ROOT / "colab_bundle.zip"
STAGE = ROOT / "colab" / "_stage"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-review", action="store_true", help="also ship lines corrected in scripts/review_web.py")
    a = ap.parse_args()
    shutil.rmtree(STAGE, ignore_errors=True)
    (STAGE / "images").mkdir(parents=True)
    (STAGE / "data").mkdir()

    def put(row: dict) -> str:
        dst = f"images/{Path(row['image_path']).name}"
        shutil.copy(ROOT / row["image_path"], STAGE / dst)
        return dst

    train, val = load_data()
    own = []
    for r in train + val:
        if r["source_document"].startswith("review:") and not a.include_review:
            continue
        if not r["source_document"].startswith("review:"):
            assert_sendable({"image_path": r["image_path"], "source_document": r["source_document"]})
        own.append({"image": put(r), "text": r["text"], "page": r["page"], "src": r.get("src", "human")})
    gold_docs = {json.loads(l)["image_path"]: json.loads(l)["source_document"] for l in (ROOT / "dataset" / "gold.jsonl").read_text(encoding="utf-8").splitlines()}
    gold = []
    for r in load_truth(DEFAULT_TRUTH):
        assert_sendable({"image_path": r["image_path"], "source_document": gold_docs[r["image_path"]]})
        gold.append({"image": put(r), "text": r["text"], "page": r["page"]})
    for name, rows in (("own", own), ("gold", gold)):
        (STAGE / "data" / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    code = STAGE / "code"
    for src, dst in (("pipeline/normalizer.py", "pipeline/normalizer.py"), ("training/eval/metrics.py", "training/eval/metrics.py")):
        (code / Path(dst).parent).mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / src, code / dst)
    for d in ("pipeline", "training", "training/eval"):
        (code / d / "__init__.py").write_text("")
    shutil.copy(ROOT / "colab" / "run_colab.py", STAGE / "run_colab.py")
    exclude = sorted(p.stem for p in (ROOT / "bakeoff" / "dastkhat_50" / "images").glob("*.jpg"))
    (STAGE / "data" / "dastkhat_exclude.json").write_text(json.dumps(exclude))  # the 50 public bake-off images stay out of training
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(STAGE.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(STAGE))
    shutil.rmtree(STAGE)
    print(f"{OUT.name}: {len(own)} own lines, {len(gold)} gold lines (test only), {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
