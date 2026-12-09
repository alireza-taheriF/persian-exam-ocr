"""
Domain-aware contextual post-correction module with 426K Persian vocabulary.
"""
from __future__ import annotations

import collections
import json
import logging
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse

import requests

from pipeline.normalizer import ZWNJ, normalize_text
from training.eval.metrics import levenshtein

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
_FREQ_LIST = ROOT / "htr_eval" / "data" / "fa_50k.txt"
_DB_WORDS = ROOT / "htr_eval" / "data" / "persian_words_database.txt"
_EXT_TRAIN = ROOT / "dataset" / "external" / "hw_lines" / "train.jsonl"
_TRAIN_JSONL = ROOT / "dataset" / "train.jsonl"

_PUNCT = re.compile(r"[^\w]|_", re.UNICODE)
_DIGITS = re.compile(r"[0-9۰-۹٠-٩]")
_LATIN = re.compile(r"[A-Za-z]")

_LEXICON: set[str] | None = None
MAX_EDIT_RATIO = 0.5

SYSTEM_PROMPT = (
    "You post-correct OCR output of Persian handwriting. You get JSON with OCR lines and may fix single words.\n"
    "Rules:\n"
    "- Fix a word only when the context clearly demands it: OCR letter confusions (ق/ف/غ, ج/چ/ح/خ, ب/پ/ت/ث/ن/ی), "
    "wrong or missing dots, and misspellings of a real Persian word.\n"
    "- Never add, remove, translate or paraphrase content. Keep the number of words the same.\n"
    "- Keep all numbers and symbols exactly as they are. Never write Latin letters or digits that are not in the input line.\n"
    "- If unsure, leave the word unchanged. Unreadable fragments stay as they are.\n"
    'Return only JSON: {"lines":[{"id":<id>,"text":"<corrected line>"}]} with exactly one entry per input line.'
)


def key(word: str) -> str:
    return _PUNCT.sub("", normalize_text(word).replace(ZWNJ, "").replace("ً", ""))


def get_lexicon() -> set[str]:
    global _LEXICON
    if _LEXICON is not None:
        return _LEXICON

    lex: set[str] = set()
    if _DB_WORDS.exists():
        for line in _DB_WORDS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                lex.add(key(line.strip()))

    if _EXT_TRAIN.exists():
        with open(_EXT_TRAIN, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    for w in (json.loads(l).get("text") or "").split():
                        lex.add(key(w))

    if _FREQ_LIST.exists():
        for line in _FREQ_LIST.read_text(encoding="utf-8").splitlines():
            if line.strip():
                lex.add(key(line.split()[0]))

    lex.discard("")
    _LEXICON = lex
    logger.info("Loaded grand Persian lexicon: %d words", len(_LEXICON))
    return _LEXICON


def apply_guards(orig: str, new: str, lex: set[str]) -> str:
    o, n = orig.split(), new.split()
    if new.strip() == orig.strip() or abs(len(n) - len(o)) > 1:
        return orig

    if (_DIGITS.search(new) and set(_DIGITS.findall(new)) - set(_DIGITS.findall(orig))) or \
            (_LATIN.search(new) and set(_LATIN.findall(new)) - set(_LATIN.findall(orig))):
        return orig

    out: list[str] = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, o, n, autojunk=False).get_opcodes():
        if op == "equal":
            out += o[i1:i2]
            continue
        if i1 == i2 or j1 == j2:
            out += o[i1:i2]
        elif levenshtein(ka := " ".join(map(key, o[i1:i2])), kb := " ".join(map(key, n[j1:j2]))) > MAX_EDIT_RATIO * max(len(ka), len(kb)):
            out += o[i1:i2]
        elif any(key(w) not in lex for w in n[j1:j2] if key(w) and not _DIGITS.search(w)):
            out += o[i1:i2]
        else:
            out += n[j1:j2]
    return " ".join(out)


_CONFUSION_GROUPS: tuple[str, ...] = (
    "بپتثنی", "جچحخ", "دذ", "رزژ", "سش", "صض", "طظ", "عغ", "فق", "کگ", "هة",
)
_CONFUSION_MAP: dict[str, tuple[str, ...]] = {
    ch: tuple(c for c in grp if c != ch) for grp in _CONFUSION_GROUPS for ch in grp
}
_FREQ_RANK: dict[str, int] | None = None


def _load_freq_rank() -> dict[str, int]:
    global _FREQ_RANK
    if _FREQ_RANK is not None:
        return _FREQ_RANK
    freq: dict[str, int] = {}
    if _FREQ_LIST.exists():
        for rank, line in enumerate(_FREQ_LIST.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip():
                k = key(line.split()[0])
                if k:
                    freq.setdefault(k, rank)
    _FREQ_RANK = freq
    return _FREQ_RANK


def is_visual_confusion(a: str, b: str) -> bool:
    ka, kb = key(a), key(b)
    if not ka or len(ka) != len(kb) or ka == kb:
        return False
    diffs = 0
    for ca, cb in zip(ka, kb):
        if ca == cb:
            continue
        if cb not in _CONFUSION_MAP.get(ca, ()):
            return False
        diffs += 1
    return 1 <= diffs <= 2


def correct_lines_offline(
    lines: list[str],
    *,
    exam_context: str | None = None,
    glossary: list[str] | None = None,
) -> list[str]:
    """Fast zero-LLM offline visual-confusion corrector using Persian lexicon + exam glossary."""
    lex = get_lexicon()
    freq = _load_freq_rank()
    glossary_keys = {key(w) for t in (glossary or []) for w in str(t).split() if key(w)}
    if exam_context:
        glossary_keys.update(key(w) for w in exam_context.split() if len(key(w)) >= 3)

    out: list[str] = []
    for line in lines:
        if not line.strip():
            out.append(line)
            continue
        fixed: list[str] = []
        for word in line.split():
            k = key(word)
            if not word or _DIGITS.search(word) or _LATIN.search(word) or len(k) < 3 or k in lex or k in glossary_keys:
                fixed.append(word)
                continue
            m = re.match(r"^([^\w]*)(.*?)([^\w]*)$", word, flags=re.UNICODE)
            prefix, core, suffix = (m.group(1), m.group(2), m.group(3)) if m else ("", word, "")
            norm_core = normalize_text(core)
            cands: list[tuple[int, int, str]] = []
            for idx, ch in enumerate(norm_core):
                for alt in _CONFUSION_MAP.get(ch, ()):
                    cand = norm_core[:idx] + alt + norm_core[idx + 1 :]
                    ck = key(cand)
                    if ck in glossary_keys:
                        cands.append((0, 0, cand))
                    elif ck in freq and freq[ck] <= 25000:
                        cands.append((1, freq[ck], cand))
            if cands:
                cands.sort(key=lambda item: (item[0], item[1]))
                best = cands[0]
                if best[0] == 0 and len({c[2] for c in cands if c[0] == 0}) == 1:
                    fixed.append(f"{prefix}{best[2]}{suffix}")
                elif best[0] == 1 and (len(cands) == 1 or cands[1][1] >= best[1] * 3):
                    fixed.append(f"{prefix}{best[2]}{suffix}")
                else:
                    fixed.append(word)
            else:
                fixed.append(word)
        out.append(" ".join(fixed))
    return out


def correct_lines(
    lines: list[str],
    model: str = "qwen3:8b",
    base_url: str | None = None,
    *,
    exam_context: str | None = None,
    glossary: list[str] | None = None,
) -> list[str]:
    if not lines or os.environ.get("OCR_POST_CORRECT", "1") == "0":
        return lines

    base_url = (base_url or os.environ.get("CORRECTOR_BASE_URL", "http://localhost:11434")).rstrip("/")
    lex = set(get_lexicon())
    for term in list(glossary or []) + ([exam_context] if exam_context else []):
        for w in str(term).split():
            if k := key(w):
                lex.add(k)

    payload_lines = [{"id": i, "text": t} for i, t in enumerate(lines) if t.strip()]
    if not payload_lines:
        return lines

    user_payload: dict[str, object] = {"context_before": [], "lines": payload_lines, "context_after": []}
    if exam_context and exam_context.strip():
        user_payload["exam_context"] = exam_context.strip()
    if glossary:
        user_payload["glossary"] = [str(g).strip() for g in glossary if str(g).strip()][:50]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]

    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0},
    }

    try:
        r = requests.post(f"{base_url}/api/chat", json=body, timeout=(3, 60))
        if r.status_code != 200:
            raise RuntimeError(f"status {r.status_code}")
        data = json.loads(r.json()["message"]["content"])
        corrected_map = {int(x["id"]): str(x["text"]) for x in data.get("lines", [])}
        return [apply_guards(orig, corrected_map[i], lex) if i in corrected_map else orig for i, orig in enumerate(lines)]
    except Exception as exc:
        logger.warning("Local LLM post-correction skipped (%s); trying offline visual-confusion fallback.", exc)
        if os.environ.get("OCR_OFFLINE_LEXICON_CORRECT", "1").strip() == "1":
            return correct_lines_offline(lines, exam_context=exam_context, glossary=glossary)
        return lines
