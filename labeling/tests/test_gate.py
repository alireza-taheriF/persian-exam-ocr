import pytest

from labeling import privacy


def test_gate_blocks_unlisted_and_eval(tmp_path, monkeypatch):
    monkeypatch.setattr(privacy, "ALLOWLIST", tmp_path / "a.json")
    (tmp_path / "a.json").write_text('{"docA": {"send": true}, "docB": {"send": false}}')
    privacy.assert_sendable({"image_path": "dataset/lines_v3/x.jpg", "source_document": "docA"})
    with pytest.raises(PermissionError):
        privacy.assert_sendable({"image_path": "dataset/lines_v3/x.jpg", "source_document": "docB"})
    with pytest.raises(PermissionError):
        privacy.assert_sendable({"image_path": "eval/new_gold/x.jpg", "source_document": "docA"})
    with pytest.raises(PermissionError):
        privacy.assert_sendable({"image_path": "dataset/x.jpg", "source_document": "unknown"})
    privacy.assert_sendable({"image_path": "synthetic", "synthetic": True})
