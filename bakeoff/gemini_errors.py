"""Top word errors of one DastKhat engine, classified. python bakeoff/gemini_errors.py [engine] (cache only, no API call)."""
import re
import sys
from collections import Counter
from difflib import SequenceMatcher

from bakeoff.score_manual import CACHE, TRUTH, load_jsonl, load_truth, strip_caption
from pipeline.normalizer import normalize_text

FOLD = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", **{c: str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}, **{c: str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}})
compact = lambda s: re.sub(r"[\s‌]", "", s)  # noqa: E731
nopunct = lambda s: re.sub(r"[.,،؛:؟?!«»()\-]", "", s)  # noqa: E731


def classify(a: str, b: str) -> str:
    if compact(a) == compact(b):
        return "spacing/ZWNJ"
    if compact(a).translate(FOLD) == compact(b).translate(FOLD):
        return "orthographic variant"
    if nopunct(compact(a)) == nopunct(compact(b)):
        return "punctuation only"
    return "real misreading"


def main(engine: str = "gemini") -> None:
    truth = load_truth(TRUTH)
    preds = {r["image_path"]: r["text"] for r in load_jsonl(CACHE / f"{engine}.dk50.jsonl")}
    errs: list[tuple[str, str]] = []
    for r in truth:
        if r["image_path"] not in preds:
            continue
        ref, hyp = normalize_text(r["text"]).split(), normalize_text(strip_caption(preds[r["image_path"]])).split()
        for op, i1, i2, j1, j2 in SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
            if op != "equal":
                errs.append((" ".join(ref[i1:i2]) or "∅", " ".join(hyp[j1:j2]) or "∅"))
    kinds = Counter(classify(a, b) if "∅" not in (a, b) else "real misreading" for a, b in errs)
    print(f"{engine}: {len(errs)} error spans over {len({p for p in preds})} images; classes: {dict(kinds)}")
    print("| # | reference | output | class |\n|---|---|---|---|")
    for i, (a, b) in enumerate(errs[:15], 1):
        print(f"| {i} | {a} | {b} | {classify(a, b) if '∅' not in (a, b) else 'real misreading'} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
