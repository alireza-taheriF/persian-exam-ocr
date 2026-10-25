"""Contact sheets of numbered line crops, 8 per PNG, for reading/transcribing by Claude (or a human).

    .venv/bin/python -m labeling.montage gold-subset /private/tmp/.../mont      # 48 gold lines
    .venv/bin/python -m labeling.montage pilot <outdir> [--start N --count M]    # pilot queue rows
Every row passes labeling.privacy.assert_sendable first (the same gate as any hosted model).
Writes <outdir>/m_XX.png and <outdir>/index.json: {"m_XX": [{"n": 1, "image_path": ...}, ...]}.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from labeling.privacy import ROOT, assert_sendable

FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 28)
W, H, PER = 1500, 96, 8


def sheet(rows: list[dict], path: Path) -> list[dict]:
    img = Image.new("RGB", (W, PER * (H + 8)), "white")
    d, y, out = ImageDraw.Draw(img), 0, []
    for n, r in enumerate(rows, 1):
        assert_sendable(r)
        c = Image.open(ROOT / r["image_path"]).convert("RGB")
        c.thumbnail((W - 70, H))
        d.text((6, y + H // 2 - 16), str(n), fill="#c00", font=FONT)
        img.paste(c, (60, y))
        d.line((0, y + H + 3, W, y + H + 3), fill="#bbb")
        y += H + 8
        out.append({"n": n, "image_path": r["image_path"], "source_document": r.get("source_document", "")})
    img.crop((0, 0, W, y)).save(path)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=("gold-subset", "pilot"))
    ap.add_argument("out")
    ap.add_argument("--queue", default="dataset/pilot_queue.jsonl")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=0)
    a = ap.parse_args()
    if a.which == "gold-subset":
        from labeling.shootout import rows_for
        rows = rows_for("subset")
    else:
        rows = [json.loads(l) for l in (ROOT / a.queue).read_text(encoding="utf-8").splitlines()]
    if a.count:
        rows = rows[a.start:a.start + a.count]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for i in range(0, len(rows), PER):
        name = f"m_{i // PER:02d}"
        index[name] = sheet(rows[i:i + PER], out / f"{name}.png")
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False))
    print(f"{len(rows)} rows -> {len(index)} sheets in {out}")


if __name__ == "__main__":
    main()
