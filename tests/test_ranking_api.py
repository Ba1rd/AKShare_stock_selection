import pytest

import app as web


@pytest.fixture
def client():
    return web.app.test_client()


def screen(client, **options):
    payload = dict(mode="demo", symbols=["000001", "600000", "601088"], end="2025-11-19")
    result = client.post("/api/screen", json={**payload, **options})
    assert result.status_code == 200 and not result.json["errors"]
    return [r["id"] for r in result.json["rows"]]


def test_rankings_use_all_snapshots_and_reuse_exact_daily_scores(client, monkeypatch):
    ids = screen(client)
    payload = {"ids": ids, "top_k": 2, "periods": 20}
    data = client.post("/api/ranking", json=payload).json
    assert data and data["pool_size"] == 3 and data["dates"] == 20
    assert data["end"] == "2025-11-18" and data["daily"][-1]["next_date"] == "2025-11-19"
    assert data["top_rate"] - data["pool_rate"] == pytest.approx(data["lift"])

    def forbidden(*args):
        pytest.fail("Should reuse predictions for the same snapshot")

    monkeypatch.setattr(web.Predictor, "fit", forbidden)
    result = client.post("/api/ranking", json={**payload, "top_k": 1})
    assert result.json["pool_rate"] == data["pool_rate"]
    single = client.post("/api/evaluate", json={"id": ids[0]})
    assert single.json["count"] == 20


def test_longer_horizon(client):
    token = screen(client, symbols=["600000"])[0]
    result = client.post("/api/evaluate", json={"id": token, "periods": 60})
    assert result.json["count"] == 60
    assert 0 <= result.json["brier_prior"] <= 1


@pytest.mark.parametrize("periods", [0, 121, 20.0, "20", True, None, []])
def test_invalid_window(client, periods):
    ids = screen(client, symbols=["600000", "000001"])
    for path, params in [("ranking", dict(ids=ids, top_k=1)), ("evaluate", dict(id=ids[0]))]:
        assert client.post("/api/" + path, json={**params, "periods": periods}).status_code == 400


def test_stale_missing_and_incompatible_snapshots(client, monkeypatch):
    monkeypatch.setattr(web, "fetch_daily", web.demo_history)
    monkeypatch.setattr(web, "fetch_quotes", lambda symbol, raw: raw)
    a, b, _ = screen(client)
    future = screen(client, symbols=["600000"], end="2025-11-20")[0]
    live = screen(client, symbols=["600000"], mode="live")[0]
    duplicate = screen(client, refresh=True)[0]
    for ids in ([a, a], [a, duplicate], [a, future], [a, live], [a], [a, []], None, "abc"):
        res = client.post("/api/ranking", json={"ids": ids, "top_k": 1})
        assert res.status_code == 400
    assert client.post("/api/ranking", json={"ids": [a, "missing"], "top_k": 1}).status_code == 404
    for k in (True, "1", 0, 2):
        assert client.post("/api/ranking", json={"ids": [a, b], "top_k": k}).status_code == 400
