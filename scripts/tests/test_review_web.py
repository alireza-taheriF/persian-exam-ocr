import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from io import BytesIO

from PIL import Image

from scripts import review_web


def call(port, path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body)
    return urllib.request.urlopen(req).read()


def fake_job(page, mode, report):
    report("ocr", "fake")
    return [{"block": 0, "crop": Image.new("RGB", (200, 40), "white"), "text": "سلام دنیا"},
            {"block": 0, "crop": Image.new("RGB", (200, 40), "white"), "text": ""}]


def test_upload_edit_save_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(review_web, "SESSIONS", tmp_path / "sessions")
    monkeypatch.setattr(review_web, "LABELS", tmp_path / "labels.jsonl")
    review_web.SESSIONS.mkdir()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), review_web.make_handler(fake_job))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    buf = BytesIO()
    Image.new("RGB", (50, 50), "white").save(buf, "PNG")
    sid = json.loads(call(port, "/api/upload?mode=fast", buf.getvalue()))["id"]
    for _ in range(50):
        st = json.loads(call(port, f"/api/status/{sid}"))
        if st["state"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert st["state"] == "done" and [l["draft"] for l in st["lines"]] == ["سلام دنیا", ""]
    assert st["lines"][1]["skip"] is True  # an empty draft starts as skipped
    assert call(port, f"/crop/{sid}/001.png")[:4] == b"\x89PNG"
    out = json.loads(call(port, "/api/save", json.dumps({"id": sid, "lines": [{"n": 1, "text": "سلام جهان", "skip": False}, {"n": 2, "text": "", "skip": True}]}).encode()))
    assert out == {"saved": 1, "skipped": 1}
    rows = [json.loads(l) for l in review_web.LABELS.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["text"] == "سلام جهان" and rows[0]["edited"] is True and rows[1]["skip"] is True
    again = json.loads(call(port, f"/api/status/{sid}"))
    assert again["lines"][0]["text"] == "سلام جهان"  # reopening shows the saved correction
    for bad in ("/crop/..%2F..%2Fetc/001.png", "/page/notanid.jpg"):
        try:
            call(port, bad)
            raise AssertionError("path traversal not blocked")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    srv.shutdown()
