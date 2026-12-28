"""Exercise the real predictor without requesting external market data."""
from importlib.util import find_spec

import pytest


def test_web_entry_point():
    assert find_spec("app") is not None, "Missing local screener entry point"


@pytest.fixture
def web():
    import app

    app.app.config.update(TESTING=True)
    return app


def test_dashboard(web):
    client = web.app.test_client()
    response = client.get("/")
    assert response.status_code == 200
    for text in ("AKShare", "自选股", "离线演示", "筛选", "历史验证", "导出"):
        assert text in response.get_data(as_text=True)
    for path in ("app.js", "style.css", "chart.js"):
        with client.get("/static/" + path) as asset:
            assert asset.status_code == 200


def screen(web, **opts):
    data = dict(symbols=["000001", "600000", "000001"], end="2025-04-18", mode="demo")
    return web.app.test_client().post("/api/screen", json={**data, **opts})


@pytest.mark.parametrize("opts", [
    {"symbols": []}, {"symbols": "000001"}, {"symbols": [1]},
    {"symbols": ["../../"]}, {"symbols": ["600000"] * 21},
    {"mode": "fake"}, {"end": "2099-12-30"}, {"end": "2026-02-30"},
    {"end": "2000-01-01"}, {"mode": []}, {"end": 20251001},
])
def test_invalid_inputs(web, opts):
    response = screen(web, **opts)
    assert response.status_code == 400
    assert response.json["error"]


def test_offline_ranking_and_snapshot(web, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Demo sent a live request")
    monkeypatch.setattr(web, "fetch_daily", forbidden)
    data = screen(web).json
    assert data["mode"] == "demo" and not data["errors"]
    rows = data["rows"]
    assert len(rows) == 2 and {r["symbol"] for r in rows} == {"000001", "600000"}
    assert 1 >= rows[0]["score"] >= rows[1]["score"] >= 0
    row = rows[0]
    assert row["source"] == "离线演示"
    assert row["date"] == row["bars"][-1]["date"] == "2025-04-18"
    assert row["close"] == row["bars"][-1]["close"] and len(row["bars"]) == 140
    assert row["samples"] >= 20
    monkeypatch.setattr(web, "demo_history", forbidden)
    result = web.app.test_client().post("/api/evaluate", json={"id": row["id"]}).json
    assert result["count"] == 20
    assert result["records"][-1]["date"] < row["date"]
    assert 0 <= result["accuracy"] <= 1 and 0 <= result["brier"] <= 1


def test_partial_failure_and_no_simulated_fallback(web, monkeypatch):
    raw = web.demo_history("600000", end_date="20250418")
    raw.attrs["source"] = "测试行情"

    def fetch(symbol, **kwargs):
        assert kwargs["end_date"] == "20250418"
        if symbol == "000001":
            raise RuntimeError("行情不可用")
        return raw

    monkeypatch.setattr(web, "fetch_daily", fetch)
    monkeypatch.setattr(web, "fetch_quotes", lambda symbol, history: history, raising=False)
    data = screen(web, mode="live").json
    assert [r["symbol"] for r in data["rows"]] == ["600000"]
    assert data["rows"][0]["source"] == "测试行情"
    assert data["errors"][0]["symbol"] == "000001"
    assert not screen(web, mode="live", symbols=["000001"]).json["rows"]


def test_unknown_snapshot_and_malformed_payload(web):
    client = web.app.test_client()
    assert client.post("/api/evaluate", json={"id": "missing"}).status_code == 404
    assert client.post("/api/evaluate", json={"id": []}).status_code == 400
    assert client.post("/api/screen", json=[1]).status_code == 400
    assert client.post("/api/screen", data="{}").status_code == 400


@pytest.mark.parametrize("unavailable", [False, True])
def test_quotes_are_separate_from_training(web, monkeypatch, unavailable):
    raw = web.demo_history("600000", end_date="20250418")
    raw.attrs.update(source="模型数据源", stale=True)
    monkeypatch.setattr(web, "fetch_daily", lambda *args, **kwargs: raw)

    def quotes(symbol, history):
        if unavailable:
            raise RuntimeError("无报价")
        return history.assign(close=history.close * 2)

    monkeypatch.setattr(web, "fetch_quotes", quotes, raising=False)
    row = screen(web, mode="live", symbols=["600000"]).json["rows"][0]
    assert row["stale"] is True
    assert row["basis"] == ("后复权" if unavailable else "未复权")
    assert row["close"] == raw.close.iloc[-1] * (1 if unavailable else 2)
