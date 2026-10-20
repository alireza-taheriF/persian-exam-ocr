import time

import pytest

import labeling.ratelimit as rl


def test_spacing_and_daily_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_REQ_PER_MIN", "120")
    monkeypatch.setenv("GEMINI_MAX_REQ_PER_DAY", "3")
    monkeypatch.setattr(rl, "STATE", tmp_path / "q.json")
    lim, t = rl.Limiter(), time.monotonic()
    for _ in range(3):
        lim.acquire()
    assert time.monotonic() - t >= 0.9
    with pytest.raises(rl.DailyQuotaExhausted):
        lim.acquire()


def test_refuses_without_limits(monkeypatch):
    monkeypatch.setattr(rl, "_env", lambda name: None)
    with pytest.raises(SystemExit):
        rl.Limiter()
