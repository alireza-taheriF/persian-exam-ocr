#!/usr/bin/env python3
"""Local review page: drop in a handwritten sheet, get the text line by line, fix it, save it for training.

    .venv-surya/bin/python scripts/review_web.py            # then open http://127.0.0.1:8770
    OCR_PYTHON=.venv/bin/python is used for the OCR worker; "accurate" mode needs the ensemble setup in the README.

Everything stays on this machine (binds 127.0.0.1, no hosted model). Per sheet it keeps review_data/sessions/<id>/
(page, line crops, drafts). "Save" appends your corrected lines to dataset/review_labels.jsonl; the last save of a line
wins, a ticked "skip" drops that line from training. Both paths are git-ignored because they hold private pages.
`python -m htr_eval.lora_train` picks these labels up automatically.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run as a script: pipeline/ and htr_eval/ live at the repo root
SESSIONS = ROOT / "review_data" / "sessions"
LABELS = ROOT / "dataset" / "review_labels.jsonl"
ID_RE = re.compile(r"^\d{14}-[0-9a-f]{4}$")
MAX_BYTES = 40 * 1024 * 1024
JOB_LOCK = threading.Lock()  # one sheet at a time: the models fill the memory

PAGE = """<!doctype html><meta charset=utf-8><title>Review</title>
<style>body{font:16px system-ui;max-width:1100px;margin:16px auto;padding:0 16px}
.row{display:flex;gap:12px;align-items:center;margin:10px 0;border-bottom:1px solid #ddd;padding-bottom:10px}
.row img{width:55%;border:1px solid #999;background:#fff}.row input[type=text]{flex:1;font-size:24px;direction:rtl;padding:6px}
.edited{background:#fff6d6}.skip{opacity:.45}small{color:#666}button{font-size:16px;padding:8px 16px}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;z-index:2}</style>
<h2>Review a sheet</h2>
<div id=bar>
 <input type=file id=f accept="image/*">
 <select id=mode><option value=accurate>accurate (4-engine vote, ~25 s/line)</option><option value=fast>fast (1 engine, ~3 s/line)</option></select>
 <button onclick=up()>Read</button> <span id=st></span>
 <button id=save style="display:none" onclick=save()>Save corrections</button>
 <a id=exp style="display:none" target=_blank>report for the professor</a>
</div>
<div id=recent></div>
<p id=hint style="display:none"><small>Missed a line? Drag a box around it on the page below: it is added to the list with a draft you can fix.</small></p>
<div id=wrap style="position:relative;display:none;max-width:100%;touch-action:none"><img id=page style="max-width:100%;display:block"><div id=sel style="position:absolute;border:2px solid #d00;display:none;pointer-events:none"></div></div>
<div id=lines></div>
<script>
let sid=null,drafts=[],poll=null;const $=i=>document.getElementById(i);
async function up(){const f=$('f').files[0];if(!f)return;$('st').textContent='uploading…';
 const r=await fetch('/api/upload?mode='+$('mode').value,{method:'POST',body:f});const j=await r.json();
 if(j.error){$('st').textContent=j.error;return}open_(j.id)}
function open_(id){sid=id;$('lines').innerHTML='';$('save').style.display='none';$('page').src='/page/'+id;$('wrap').style.display='';$('hint').style.display='';
 clearInterval(poll);poll=setInterval(tick,3000);tick()}
async function tick(){const j=await (await fetch('/api/status/'+sid)).json();$('st').textContent=j.state+(j.message?' — '+j.message:'');
 if(j.state==='done'){clearInterval(poll);draw(j.lines)}if(j.state==='error')clearInterval(poll)}
function draw(lines){const box=$('lines');box.innerHTML='';lines.forEach(addRow);$('save').style.display=''}
function addRow(l){const box=$('lines');{const d=document.createElement('div');d.className='row';d.dataset.n=l.n;
  d.innerHTML='<small>'+l.n+'</small><img src="/crop/'+sid+'/'+l.n+'.png"><input type=text dir=rtl><label><input type=checkbox class=sk> skip</label>';
  const t=d.querySelector('input[type=text]'),s=d.querySelector('.sk');t.value=l.text;s.checked=!!l.skip;
  const mark=()=>{d.classList.toggle('edited',t.value!==l.draft);d.classList.toggle('skip',s.checked)};
  t.oninput=mark;s.onchange=mark;mark();
  t.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();const nx=d.nextElementSibling;if(nx)nx.querySelector('input[type=text]').focus()}};box.appendChild(d)}}
let a=null;const W=()=>$('page');
function pt(e){const r=W().getBoundingClientRect();return[Math.min(Math.max(e.clientX-r.left,0),r.width),Math.min(Math.max(e.clientY-r.top,0),r.height)]}
$('wrap').addEventListener('pointerdown',e=>{if(!sid)return;a=pt(e);$('sel').style.display='block';e.preventDefault()});
window.addEventListener('pointermove',e=>{if(!a)return;const b=pt(e),s=$('sel').style;s.left=Math.min(a[0],b[0])+'px';s.top=Math.min(a[1],b[1])+'px';s.width=Math.abs(a[0]-b[0])+'px';s.height=Math.abs(a[1]-b[1])+'px'});
window.addEventListener('pointerup',async e=>{if(!a)return;const b=pt(e),k=W().naturalWidth/W().getBoundingClientRect().width,x1=Math.min(a[0],b[0])*k,x2=Math.max(a[0],b[0])*k,y1=Math.min(a[1],b[1])*k,y2=Math.max(a[1],b[1])*k;a=null;$('sel').style.display='none';
 if(x2-x1<12||y2-y1<6)return;$('st').textContent='reading the new line…';
 const j=await (await fetch('/api/addline',{method:'POST',body:JSON.stringify({id:sid,box:[x1,y1,x2,y2]})})).json();
 if(j.error){$('st').textContent=j.error;return}addRow(j.line);$('save').style.display='';$('st').textContent='added line '+j.line.n;
 const rows=document.querySelectorAll('.row');rows[rows.length-1].scrollIntoView({block:'center'});rows[rows.length-1].querySelector('input[type=text]').focus()})
async function save(){const rows=[...document.querySelectorAll('.row')].map(d=>({n:+d.dataset.n,text:d.querySelector('input[type=text]').value,skip:d.querySelector('.sk').checked}));
 const j=await (await fetch('/api/save',{method:'POST',body:JSON.stringify({id:sid,lines:rows})})).json();$('st').textContent='saved '+j.saved+' lines for training ('+j.skipped+' skipped)';$('exp').href='/export/'+sid;$('exp').style.display=''}
(async()=>{const j=await (await fetch('/api/sessions')).json();$('recent').innerHTML=j.map(s=>'<a href="#" onclick="open_(\\''+s+'\\');return false">'+s+'</a>').join(' · ')})();
</script>"""


def default_job(page: Path, mode: str, report) -> list[dict]:
    """Layout + line detection + OCR with the real pipeline (needs the app venv: surya 0.6 + the OCR worker)."""
    import cv2

    from pipeline.layout import detect_blocks
    from pipeline.ocr import read_lines, read_ruled_lines
    from pipeline.preprocess import enhance_page_rgb
    raw = cv2.cvtColor(cv2.imread(str(page)), cv2.COLOR_BGR2RGB)
    engines = _vote() if mode == "accurate" else []
    report("layout", "looking for printed rules (notebook paper)")
    ruled = read_ruled_lines(raw, engines=engines)
    if ruled is not None:
        return ruled
    rgb = enhance_page_rgb(raw)
    report("layout", "finding text blocks")
    blocks = detect_blocks(rgb)
    report("ocr", f"{len(blocks)} blocks; reading lines ({'4-engine vote' if mode == 'accurate' else '1 engine'})")
    return read_lines(rgb, blocks, engines=engines)


def _vote() -> list[str]:
    from pipeline.ocr import _ENSEMBLE_DEFAULT
    return _ENSEMBLE_DEFAULT.split(",")


def _write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _read(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def latest_labels() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if LABELS.exists():
        for l in LABELS.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                out[r["image_path"]] = r
    return out


def default_draft(crop) -> str:
    """Draft text for a hand-drawn line: the single default engine (needs the OCR worker), blank on failure."""
    try:
        from pipeline.ocr import _is_loop, recognize_line
        t = recognize_line(crop).strip()
        return "" if _is_loop(t) else t
    except Exception:
        return ""


def build_export(sid: str) -> str:
    """One self-contained HTML report: the sheet, then per line the crop, the OCR draft and the corrected text."""
    import base64
    from html import escape
    from io import BytesIO

    from PIL import Image
    d = SESSIONS / sid
    meta, saved = _read(d / "meta.json", {}), latest_labels()
    lines = _read(d / "lines.json", [])
    page = Image.open(d / "page.jpg").convert("RGB")
    page.thumbnail((1000, 1000))
    buf = BytesIO()
    page.save(buf, "JPEG", quality=85)
    rows, edited, kept = [], 0, 0
    for l in lines:
        r = saved.get(f"review_data/sessions/{sid}/crops/{l['n']:03d}.png")
        text, skip = (r["text"], bool(r.get("skip"))) if r else (l["text"], l["skip"])
        if skip:
            continue
        kept += 1
        changed = text.strip() != l["draft"].strip()
        edited += changed
        img = base64.b64encode((d / "crops" / f"{l['n']:03d}.png").read_bytes()).decode()
        rows.append(f"<tr class='{'ed' if changed else ''}'><td>{l['n']}</td><td><img src='data:image/png;base64,{img}'></td>"
                    f"<td dir=rtl>{escape(l['draft'])}</td><td dir=rtl>{escape(text)}</td></tr>")
    engine = "4-engine word vote (gemma3:12b, qwen3-vl:8b, qwen3vl-fa, kraken)" if meta.get("mode") == "accurate" else "single engine (qwen3vl-fa)"
    return f"""<!doctype html><meta charset=utf-8><title>OCR report {sid}</title>
<style>body{{font:15px system-ui;max-width:1100px;margin:20px auto;padding:0 16px}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:6px;vertical-align:middle}}td img{{max-width:100%}}tr.ed td:last-child{{background:#fff3c4}}th{{background:#eee}}
.note{{background:#f4f4f4;padding:10px 14px;border-radius:6px;font-size:14px}}</style>
<h2>OCR report for one handwritten sheet</h2>
<p>Session {sid}, read {escape(str(meta.get('created', '')))} with: <b>{engine}</b>. All processing ran locally on one Mac.<br>
{kept} lines kept, <b>{edited}</b> of them corrected by a person (highlighted).</p>
<img src='data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}' style='max-width:50%'>
<table><tr><th>#</th><th>line image</th><th>OCR draft</th><th>corrected text</th></tr>{''.join(rows)}</table>
<div class=note><b>How good is the OCR draft? (measured, not promised)</b><br>
On 168 hand-labelled lecture-note lines (the gold test set) the 5-engine word vote reaches word accuracy 35.9% / character error rate 0.30;
the single default engine 25.7% / 0.37. On 13 lines read by hand from two ruled notebook pages, cutting along the printed rules and voting
over 3 engines gave a character error rate of 0.31 (about 69% of characters right; most words still need correction). Corrected lines
are stored to retrain the model.</div>"""


def make_handler(run_job=default_job, draft_line=default_draft):
    def work(sid: str, mode: str) -> None:
        d = SESSIONS / sid

        def report(state: str, message: str = "") -> None:
            _write(d / "status.json", {"state": state, "message": message})
        try:
            report("queued", "waiting for the previous sheet to finish")
            with JOB_LOCK:
                lines = run_job(d / "page.jpg", mode, report)
                (d / "crops").mkdir(exist_ok=True)
                meta = []
                for n, l in enumerate(lines, 1):
                    l["crop"].convert("RGB").save(d / "crops" / f"{n:03d}.png")
                    meta.append({"n": n, "draft": l["text"], "text": l["text"], "skip": not l["text"].strip(), "block": l["block"]})
                _write(d / "lines.json", meta)
            report("done", f"{len(meta)} lines")
        except Exception as exc:  # the page shows the error instead of hanging
            report("error", f"{type(exc).__name__}: {str(exc)[:300]}")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def do_GET(self):
            path = urlparse(self.path).path
            parts = path.strip("/").split("/")
            if path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/api/sessions":
                return self._json(sorted((p.name for p in SESSIONS.glob("*") if ID_RE.match(p.name)), reverse=True)[:10])
            if len(parts) >= 2 and ID_RE.match(parts[1].removesuffix(".jpg")):
                sid = parts[1].removesuffix(".jpg")
                d = SESSIONS / sid
                if parts[0] == "page" and (d / "page.jpg").exists():
                    return self._send(200, (d / "page.jpg").read_bytes(), "image/jpeg")
                if parts[0] == "crop" and len(parts) == 3 and re.fullmatch(r"\d{3}\.png", parts[2]) and (d / "crops" / parts[2]).exists():
                    return self._send(200, (d / "crops" / parts[2]).read_bytes(), "image/png")
            if len(parts) == 2 and parts[0] == "export" and ID_RE.match(parts[1]):
                if (SESSIONS / parts[1] / "lines.json").exists():
                    return self._send(200, build_export(parts[1]).encode(), "text/html; charset=utf-8")
            if parts[:2] == ["api", "status"] and len(parts) == 3 and ID_RE.match(parts[2]):
                d = SESSIONS / parts[2]
                st = _read(d / "status.json", {"state": "unknown", "message": ""})
                if st["state"] == "done":
                    saved = latest_labels()
                    lines = _read(d / "lines.json", [])
                    for l in lines:
                        r = saved.get(f"review_data/sessions/{parts[2]}/crops/{l['n']:03d}.png")
                        if r:
                            l["text"], l["skip"] = r["text"], bool(r.get("skip"))
                    st["lines"] = lines
                return self._json(st)
            self._send(404, b"", "text/plain")

        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BYTES:
                return self._json({"error": "file too large (40 MB max)"}, 413)
            body = self.rfile.read(n)
            if u.path == "/api/upload":
                from io import BytesIO

                from PIL import Image
                mode = parse_qs(u.query).get("mode", ["fast"])[0]
                try:
                    img = Image.open(BytesIO(body))
                    img.load()
                except Exception:
                    return self._json({"error": "not an image"}, 400)
                sid = time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:4]
                mode = "accurate" if mode == "accurate" else "fast"
                (SESSIONS / sid).mkdir(parents=True)
                img.convert("RGB").save(SESSIONS / sid / "page.jpg", quality=95)
                _write(SESSIONS / sid / "meta.json", {"mode": mode, "created": time.strftime("%Y-%m-%d %H:%M")})
                threading.Thread(target=work, args=(sid, mode), daemon=True).start()
                return self._json({"id": sid})
            if u.path == "/api/addline":
                req = json.loads(body or b"{}")
                sid = str(req.get("id", ""))
                d = SESSIONS / sid
                if not ID_RE.match(sid) or not (d / "lines.json").exists():
                    return self._json({"error": "unknown session"}, 404)
                from PIL import Image
                page = Image.open(d / "page.jpg")
                try:
                    x1, y1, x2, y2 = (float(v) for v in req["box"])
                except (KeyError, TypeError, ValueError):
                    return self._json({"error": "bad box"}, 400)
                x1, x2 = max(0, min(x1, x2)), min(page.width, max(x1, x2))
                y1, y2 = max(0, min(y1, y2)), min(page.height, max(y1, y2))
                if x2 - x1 < 12 or y2 - y1 < 6:
                    return self._json({"error": "box too small"}, 400)
                crop = page.convert("RGB").crop((int(x1), int(y1), int(x2), int(y2)))
                if crop.height < 64:  # same scaling as the detected lines: the engines were measured on ~100 px crops
                    k = min(6.0, 96 / crop.height)
                    crop = crop.resize((round(crop.width * k), round(crop.height * k)), Image.Resampling.LANCZOS)
                meta = _read(d / "lines.json", [])
                n = max((m["n"] for m in meta), default=0) + 1
                (d / "crops").mkdir(exist_ok=True)
                crop.save(d / "crops" / f"{n:03d}.png")
                draft = draft_line(crop)
                line = {"n": n, "draft": draft, "text": draft, "skip": False, "block": -1}
                _write(d / "lines.json", meta + [line])
                return self._json({"line": line})
            if u.path == "/api/save":
                req = json.loads(body or b"{}")
                sid = str(req.get("id", ""))
                if not ID_RE.match(sid) or not (SESSIONS / sid / "lines.json").exists():
                    return self._json({"error": "unknown session"}, 404)
                meta = {l["n"]: l for l in _read(SESSIONS / sid / "lines.json", [])}
                saved = skipped = 0
                LABELS.parent.mkdir(parents=True, exist_ok=True)
                with LABELS.open("a", encoding="utf-8") as f:
                    for r in req.get("lines", []):
                        m = meta.get(int(r["n"]))
                        if not m:
                            continue
                        text, skip = str(r.get("text", "")).strip(), bool(r.get("skip"))
                        skip = skip or not text
                        f.write(json.dumps({"image_path": f"review_data/sessions/{sid}/crops/{m['n']:03d}.png", "text": text, "skip": skip,
                                            "draft": m["draft"], "edited": text != m["draft"].strip(), "session": sid,
                                            "source_document": f"review:{sid}", "labeler": "human-reviewed", "ts": int(time.time())},
                                           ensure_ascii=False) + "\n")
                        saved, skipped = saved + (not skip), skipped + skip
                return self._json({"saved": saved, "skipped": skipped})
            self._send(404, b"", "text/plain")

    return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    SESSIONS.mkdir(parents=True, exist_ok=True)
    print(f"review page: http://127.0.0.1:{a.port}  (local only; one sheet at a time)")
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler()).serve_forever()


if __name__ == "__main__":
    main()
