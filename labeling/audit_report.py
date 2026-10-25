"""Label error rate of the Claude-read labels against the human audit (run after the audit session).

    .venv/bin/python -m labeling.audit_report
Audit = dataset/audit_queue.jsonl lines decided in dataset/human_labels.jsonl; draft = Claude's text. A line is
"wrong" when the human changed it (strict) or when it differs after content normalization (punctuation stripped,
ZWNJ = space). CER/WER of the drafts are computed against the human text with the repo's scorer.
"""
import json
import math

from htr_eval.harness import _content
from labeling.privacy import ROOT
from pipeline.normalizer import normalize_text
from scripts.label_web import state
from training.eval.metrics import corpus_cer, corpus_wer


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def main() -> None:
    drafts = {json.loads(l)["image_path"]: json.loads(l)["text"] for l in (ROOT / "htr_eval/cache/audit_drafts.jsonl").read_text(encoding="utf-8").splitlines()}
    st = state()
    done = {p: st[p] for p in drafts if p in st}
    unread = [p for p, r in done.items() if r["unreadable"]]
    use = {p: r for p, r in done.items() if not r["unreadable"]}
    refs = [normalize_text(r["text"]) for r in use.values()]
    hyps = [normalize_text(drafts[p]) for p in use]
    strict = sum(a != b for a, b in zip(refs, hyps))
    content = sum(_content(a) != _content(b) for a, b in zip(refs, hyps))
    n = len(use)
    secs = sorted(r["seconds"] for r in done.values())
    print(f"audited {len(done)} of {len(drafts)}; marked unreadable by you: {len(unread)}; compared: {n}")
    for name, k in (("strict (any change)", strict), ("content (punct/ZWNJ ignored)", content)):
        lo, hi = wilson(k, n)
        print(f"line error rate, {name}: {k}/{n} = {k / max(1, n):.1%}  (95% Wilson {lo:.1%} - {hi:.1%})")
    print(f"CER of Claude drafts vs your text: {corpus_cer(refs, hyps):.4f}   WER: {corpus_wer(refs, hyps):.4f}   "
          f"WER(content): {corpus_wer([_content(x) for x in refs], [_content(x) for x in hyps]):.4f}")
    if secs:
        print(f"seconds per line: median {secs[len(secs) // 2]:.1f}, mean {sum(secs) / len(secs):.1f}")


if __name__ == "__main__":
    main()
