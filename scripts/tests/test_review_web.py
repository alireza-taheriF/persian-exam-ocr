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


def test_hand_drawn_box_adds_a_line(tmp_path, monkeypatch):
    monkeypatch.setattr(review_web, "SESSIONS", tmp_path / "sessions")
    monkeypatch.setattr(review_web, "LABELS", tmp_path / "labels.jsonl")
    review_web.SESSIONS.mkdir()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), review_web.make_handler(fake_job, draft_line=lambda crop: "پیش نویس"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    buf = BytesIO()
    Image.new("RGB", (400, 300), "white").save(buf, "PNG")
    sid = json.loads(call(port, "/api/upload?mode=fast", buf.getvalue()))["id"]
    for _ in range(50):
        if json.loads(call(port, f"/api/status/{sid}"))["state"] == "done":
            break
        time.sleep(0.1)
    out = json.loads(call(port, "/api/addline", json.dumps({"id": sid, "box": [350, 250, 20, 200]}).encode()))
    assert out["line"]["n"] == 3 and out["line"]["draft"] == "پیش نویس"  # box corners may come in any order
    assert Image.open(BytesIO(call(port, f"/crop/{sid}/003.png"))).height == 96  # 50 px high -> scaled to 96
    json.loads(call(port, "/api/save", json.dumps({"id": sid, "lines": [{"n": 3, "text": "متن درست", "skip": False}]}).encode()))
    assert json.loads(call(port, f"/api/status/{sid}"))["lines"][2]["text"] == "متن درست"
    try:
        call(port, "/api/addline", json.dumps({"id": sid, "box": [0, 0, 5, 5]}).encode())
        raise AssertionError("tiny box accepted")
    except urllib.error.HTTPError as e:
        assert e.code == 400
    srv.shutdown()


def test_export_report_has_crops_drafts_and_corrections(tmp_path, monkeypatch):
    monkeypatch.setattr(review_web, "SESSIONS", tmp_path / "sessions")
    monkeypatch.setattr(review_web, "LABELS", tmp_path / "labels.jsonl")
    review_web.SESSIONS.mkdir()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), review_web.make_handler(fake_job))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    buf = BytesIO()
    Image.new("RGB", (50, 50), "white").save(buf, "PNG")
    sid = json.loads(call(port, "/api/upload?mode=accurate", buf.getvalue()))["id"]
    for _ in range(50):
        if json.loads(call(port, f"/api/status/{sid}"))["state"] == "done":
            break
        time.sleep(0.1)
    call(port, "/api/save", json.dumps({"id": sid, "lines": [{"n": 1, "text": "سلام جهان", "skip": False}, {"n": 2, "text": "", "skip": True}]}).encode())
    html = call(port, f"/export/{sid}").decode()
    assert "سلام دنیا" in html and "سلام جهان" in html and "data:image/png;base64" in html  # draft, correction, crop
    assert "<b>1</b> of them corrected" in html and "4-engine word vote" in html
    assert "35.9%" in html  # the honest measured numbers travel with the report
    srv.shutdown()
