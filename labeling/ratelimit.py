"""Token-bucket limiter for Gemini, driven by GEMINI_MAX_REQ_PER_MIN / GEMINI_MAX_REQ_PER_DAY in .env.

The per-minute bucket holds one token (even spacing, 60/PER_MIN s apart: the provider counts a sliding minute, so
bursts would trip it). The per-day count survives restarts in labeling/gemini_quota.json; when it is used up,
DailyQuotaExhausted is raised and the caller stops cleanly (re-run tomorrow, caches resume). Both values are
REQUIRED: without them no request is made.
"""
from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "labeling" / "gemini_quota.json"


class DailyQuotaExhausted(RuntimeError):
    pass


def _env(name: str) -> int | None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    v = os.environ.get(name, "").strip()
    return int(v) if v.isdigit() and int(v) > 0 else None


class Limiter:
    def __init__(self) -> None:
        self.per_min, self.per_day = _env("GEMINI_MAX_REQ_PER_MIN"), _env("GEMINI_MAX_REQ_PER_DAY")
        if not (self.per_min and self.per_day):
            raise SystemExit("SKIP gemini: set GEMINI_MAX_REQ_PER_MIN and GEMINI_MAX_REQ_PER_DAY (positive integers) in .env")
        self._next = 0.0

    def _count(self) -> int:
        s = json.loads(STATE.read_text()) if STATE.exists() else {}
        return s["count"] if s.get("date") == str(date.today()) else 0

    def acquire(self) -> None:
        """Block until a request may be made; counts it against today's budget."""
        n = self._count()
        if n >= self.per_day:
            raise DailyQuotaExhausted(f"{n}/{self.per_day} requests used today; resume tomorrow")
        time.sleep(max(0.0, self._next - time.monotonic()))
        self._next = time.monotonic() + 60.0 / self.per_min
        STATE.write_text(json.dumps({"date": str(date.today()), "count": n + 1}))

    def used_today(self) -> int:
        return self._count()


def describe_429(resp, key: str) -> str:
    """Body and headers of a rate-limit reply for the log, with the key removed."""
    heads = {k: v for k, v in resp.headers.items() if k.lower() not in {"set-cookie", "authorization", "x-goog-api-key"}}
    return f"HTTP {resp.status_code}\nheaders: {json.dumps(heads, ensure_ascii=False)}\nbody: {resp.text[:1500]}".replace(key, "<key>")


def retry_after_seconds(resp, attempt: int) -> float:
    """Retry-After header, else the retryDelay Gemini puts in the body, else exponential backoff (cap 120 s)."""
    h = resp.headers.get("retry-after")
    if h and h.replace(".", "", 1).isdigit():
        return float(h)
    try:
        for d in resp.json()["error"].get("details", []):
            if str(d.get("retryDelay", "")).endswith("s"):
                return float(d["retryDelay"][:-1]) + 1
    except (ValueError, KeyError, TypeError):
        pass
    return min(120.0, 15.0 * 2 ** attempt)
