"""Gated Gemini client (official google-genai SDK) for labeling allowlisted lecture-note lines.

Every request goes through `Gemini.label`: assert_sendable(row) -> rate limiter -> SDK call -> sent log.
Replies are cached on disk per (model, variant, image) so a re-run (or tomorrow's resume) never repeats a request.
"""
from __future__ import annotations

import io
import json
import os
import random
import string
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from PIL import Image, ImageDraw, ImageFont

from labeling.privacy import ROOT, assert_sendable, record_sent
from labeling.ratelimit import DailyQuotaExhausted, Limiter, retry_after_seconds  # noqa: F401

CACHE = ROOT / "labeling" / "cache"

RULES = ("متن را دقیقاً همان‌طور که نوشته شده رونویسی کن؛ املای نویسنده و ارقام را حفظ کن و هیچ چیز را اصلاح یا ترجمه نکن. "
         "هیچ توضیحی ننویس. اگر یک انسان دقیق هم نتواند آن را بخواند، legible را false و text را خالی بگذار. "
         "complete_line را true بگذار فقط اگر تصویر یک خط کامل است، نه تکه‌ای از خط. "
         'خروجی فقط JSON باشد: {"text": str, "legible": bool, "complete_line": bool}.')
PROMPT_CROP = "این تصویر یک خط از یک جزوهٔ دست‌نویس فارسی است. " + RULES
PROMPT_STACK = ("این {n} تصویر به‌ترتیب، {n} خط جداگانه از یک جزوهٔ دست‌نویس فارسی هستند. هر تصویر را مستقل رونویسی کن. "
                + RULES.replace("خروجی فقط JSON باشد: {\"text\": str, \"legible\": bool, \"complete_line\": bool}.",
                               "خروجی فقط یک آرایهٔ JSON با دقیقاً {n} عنصر به همان ترتیب تصاویر باشد؛ هر عنصر: {\"text\": str, \"legible\": bool, \"complete_line\": bool}."))
PROMPT_PAGE = ("این تصویر یک صفحهٔ جزوهٔ دست‌نویس فارسی است. فقط خطی را که داخل کادر قرمز نازک است رونویسی کن و بقیهٔ صفحه را نادیده بگیر. "
               + RULES)
SCHEMA = types.Schema(type=types.Type.OBJECT, required=["text", "legible", "complete_line"], properties={
    "text": types.Schema(type=types.Type.STRING), "legible": types.Schema(type=types.Type.BOOLEAN),
    "complete_line": types.Schema(type=types.Type.BOOLEAN)})


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def page_with_box(source_image: str, bbox: list[int], max_side: int = 2000) -> Image.Image:
    """Variant B input: the whole page, downscaled, with a thin red box around the target line."""
    page = Image.open(ROOT / source_image).convert("RGB")
    k = min(1.0, max_side / max(page.size))
    if k < 1:
        page = page.resize((round(page.width * k), round(page.height * k)), Image.Resampling.LANCZOS)
    ImageDraw.Draw(page).rectangle([c * k for c in bbox], outline=(255, 0, 0), width=3)
    return page


def list_models(client: genai.Client) -> list[str]:
    return sorted(m.name.removeprefix("models/") for m in client.models.list() if "generateContent" in (m.supported_actions or []))


class Gemini:
    def __init__(self, model: str) -> None:
        load_dotenv(ROOT / ".env")
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise SystemExit("SKIP gemini: GEMINI_API_KEY is not set in .env")
        self.model, self._key, self._lim = model, key, Limiter()
        self.client = genai.Client(api_key=key)
        self._thinking_off = True  # tried first; dropped for models that reject it

    def _thinking(self):
        """Least thinking the model allows (latency): a level for gemini-3.x, a zero budget for 2.5."""
        if not self._thinking_off:
            return None
        if self.model.startswith("gemini-3"):
            return types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
        return types.ThinkingConfig(thinking_budget=0)

    def _config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(temperature=0, response_mime_type="application/json", response_schema=SCHEMA,
                                           thinking_config=self._thinking())

    def _call(self, row: dict, contents: list, schema) -> tuple[object, float]:
        """One gated, rate-limited request (with 429/5xx handling). Returns (response, seconds of the final attempt)."""
        assert_sendable(row)
        for attempt in range(6):
            self._lim.acquire()
            record_sent(row, self.model)
            t0 = time.perf_counter()
            try:
                cfg = self._config()
                cfg.response_schema = schema
                return self.client.models.generate_content(model=self.model, config=cfg, contents=contents), round(time.perf_counter() - t0, 2)
            except errors.APIError as e:
                msg = str(e).replace(self._key, "<key>")
                if e.code == 429:
                    print(f"429 from {self.model}: {msg[:1200]}", flush=True)
                    time.sleep(retry_after_seconds(_Fake(e), attempt))
                elif e.code == 400 and "thinking" in msg.lower() and self._thinking_off:
                    self._thinking_off = False
                elif e.code in (500, 503):
                    time.sleep(10 * (attempt + 1))
                else:
                    raise
        raise RuntimeError(f"{self.model}: gave up after repeated errors")

    def label_many(self, rows: list[dict], images: list[bytes], prompt: str, variant: str) -> list[dict]:
        """Stacked request: several line crops as separate image parts, one JSON item per image in order."""
        for r in rows:
            assert_sendable(r)
        CACHE.mkdir(parents=True, exist_ok=True)
        cf = CACHE / f"{self.model}.{variant}.jsonl"
        done = {json.loads(l)["image_path"]: json.loads(l) for l in cf.read_text(encoding="utf-8").splitlines()} if cf.exists() else {}
        if all(r["image_path"] in done for r in rows):
            return [done[r["image_path"]] for r in rows]
        schema = types.Schema(type=types.Type.ARRAY, items=SCHEMA)
        parts = [types.Part.from_bytes(data=b, mime_type="image/png") for b in images]
        resp, seconds = self._call(rows[0], parts + [prompt.replace("{n}", str(len(rows)))], schema)
        try:
            items = json.loads(resp.text)
            assert len(items) == len(rows)
            recs = [{"text": str(o["text"]).strip(), "legible": bool(o["legible"]), "complete_line": bool(o["complete_line"])} for o in items]
        except (ValueError, KeyError, TypeError, AssertionError):
            recs = [{"text": "", "legible": False, "complete_line": False, "parse_error": True} for _ in rows]
        with cf.open("a", encoding="utf-8") as f:
            for r, rec in zip(rows, recs):
                rec.update(image_path=r["image_path"], seconds=round(seconds / len(rows), 2), request_seconds=seconds, stacked=len(rows))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return recs

    def label(self, row: dict, image: bytes, prompt: str, variant: str) -> dict:
        """{"text","legible","complete_line","seconds"}; cached on disk; row must pass the privacy gate."""
        CACHE.mkdir(parents=True, exist_ok=True)
        cf = CACHE / f"{self.model}.{variant}.jsonl"
        assert_sendable(row)
        if cf.exists():
            for l in cf.read_text(encoding="utf-8").splitlines():
                r = json.loads(l)
                if r["image_path"] == row["image_path"]:
                    return r
        resp, seconds = self._call(row, [types.Part.from_bytes(data=image, mime_type="image/png"), prompt], SCHEMA)
        try:
            out = json.loads(resp.text)
            rec = {"text": str(out["text"]).strip(), "legible": bool(out["legible"]), "complete_line": bool(out["complete_line"])}
        except (ValueError, KeyError, TypeError):
            rec = {"text": "", "legible": False, "complete_line": False, "parse_error": True}
        rec.update(image_path=row["image_path"], seconds=seconds)
        with cf.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec


class _Fake:
    """Adapter so retry_after_seconds can read an SDK error like an HTTP response."""
    def __init__(self, e: errors.APIError) -> None:
        self.headers = {}
        self._d = {"error": {"details": (e.details or {}).get("error", {}).get("details", []) if isinstance(e.details, dict) else []}}

    def json(self) -> dict:
        return self._d


def control_code_gate(model: str) -> bool:
    """Send a synthetic image with a random 6-letter code (no student data); keep the model only if it returns the code."""
    code = "".join(random.choices(string.ascii_uppercase, k=6))
    img = Image.new("RGB", (520, 140), "white")
    ImageDraw.Draw(img).text((20, 25), code, fill="black", font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 90))
    g = Gemini(model)
    row = {"image_path": "synthetic", "synthetic": True}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{model}.gate.jsonl").unlink(missing_ok=True)  # a fresh code every time: never serve a cached answer
    rec = g.label(row, png_bytes(img), 'خروجی JSON: متن این تصویر را در text بنویس، legible=true و complete_line=true.', "gate")
    return code in rec["text"].upper().replace(" ", "")
