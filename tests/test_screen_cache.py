"""Exercise the screen endpoint with real predictions and offline market data."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Event

import pytest

import app as web


@pytest.fixture(autouse=True)
def offline_market(monkeypatch):
    monkeypatch.setattr(web, "fetch_daily", web.demo_history)
    monkeypatch.setattr(web, "fetch_quotes", lambda symbol, raw: raw)


def screen(**options):
    data = dict(mode="live", symbols=["000001"], end="2025-04-18")
    return web.app.test_client().post("/api/screen", json={**data, **options})


def first_row(**options):
    response = screen(**options)
    assert response.status_code == 200 and not response.json["errors"]
    return response.json["rows"][0]


def test_hit_reuses_both_feeds_and_model_for_same_mode_symbol_and_end(monkeypatch):
    first = first_row()
    other = [first_row(mode="demo"), first_row(symbols=["600000"]), first_row(end="2025-04-17")]

    def forbidden(*args, **kwargs):
        pytest.fail("Cache hit requested new data or repeated the prediction")

    monkeypatch.setattr(web, "fetch_daily", forbidden)
    monkeypatch.setattr(web, "fetch_quotes", forbidden)
    monkeypatch.setattr(web, "Predictor", forbidden)
    hit = first_row(refresh=False)
    assert hit == {**first, "cached": True}
    assert first["cached"] is False and all(row["cached"] is False for row in other)
    assert datetime.fromisoformat(first["fetched_at"]).utcoffset() == timedelta(hours=8)


def test_expiry_is_five_minutes_from_original_load(monkeypatch):
    now = 1_000
    monkeypatch.setattr(web, "monotonic", lambda: now, raising=False)
    original = first_row()
    now += 299
    assert first_row()["id"] == original["id"]
    now += 1
    new = first_row()
    assert new["id"] != original["id"] and new["cached"] is False
    assert first_row()["id"] == new["id"]


def test_refresh_replaces_screen_result_but_preserves_original_evaluation(monkeypatch):
    original = first_row()

    def changed(symbol, end_date):
        return web.demo_history("600000", end_date)

    monkeypatch.setattr(web, "fetch_daily", changed)
    refreshed = first_row(refresh=True)
    assert refreshed["id"] != original["id"] and refreshed["cached"] is False
    assert refreshed["close"] != original["close"]
    assert first_row()["id"] == refreshed["id"]
    snapshot = web.get_snapshot(original["id"])
    symbol, end, mode = snapshot.key
    features = snapshot.features
    assert (symbol, end, mode) == ("000001", "20250418", "live")
    assert features.iloc[-1]["close"] == original["close"]
    result = web.app.test_client().post("/api/evaluate", json={"id": original["id"]})
    assert result.status_code == 200 and result.json["count"] == 20


@pytest.mark.parametrize("refresh", ["true", 1, 0, None, []])
def test_refresh_must_be_a_json_boolean(refresh):
    assert screen(refresh=refresh).status_code == 400


@pytest.mark.parametrize("failure", ["stale", "quotes", "daily"])
def test_unsuccessful_refresh_does_not_reuse_older_or_partial_result(monkeypatch, failure):
    original = first_row()
    with monkeypatch.context() as patch:
        def unavailable(*args, **kwargs):
            raise RuntimeError("行情暂不可用")

        def stale(symbol, end_date):
            raw = web.demo_history(symbol, end_date)
            raw.attrs["stale"] = True
            return raw

        if failure == "stale":
            patch.setattr(web, "fetch_daily", stale)
            assert first_row(refresh=True)["stale"]
        elif failure == "quotes":
            patch.setattr(web, "fetch_quotes", unavailable)
            assert first_row(refresh=True)["basis"] == "后复权"
        else:
            patch.setattr(web, "fetch_daily", unavailable)
            assert screen(refresh=True).json["errors"][0]["symbol"] == "000001"
    recovered = first_row()
    assert recovered["cached"] is False and recovered["id"] != original["id"]
    assert not recovered["stale"] and recovered["basis"] == "未复权"
    assert first_row()["cached"] is True


def test_concurrent_screens_share_one_load_while_another_stock_can_start(monkeypatch):
    started, release, other = Event(), Event(), Event()

    def load(symbol, end_date):
        if symbol == "000001":
            started.set()
            assert release.wait(5)
        else:
            other.set()
        return web.demo_history(symbol, end_date)

    monkeypatch.setattr(web, "fetch_daily", load)
    with ThreadPoolExecutor(max_workers=2) as clients:
        first = clients.submit(first_row)
        try:
            assert started.wait(5)
            second = clients.submit(screen, symbols=["000001", "600000"])
            assert other.wait(5)
        finally:
            release.set()
        rows = second.result().json["rows"]
        assert len(rows) == 2
        assert first.result()["id"] == next(r["id"] for r in rows if r["symbol"] == "000001")


def test_partial_hit_still_supports_ranking_after_eviction(monkeypatch):
    monkeypatch.setattr(web, "SNAPSHOT_LIMIT", 2)
    original = first_row()
    first_row(symbols=["600000"])
    rows = screen(symbols=["000001", "600519"]).json["rows"]
    ids = [r["id"] for r in rows]
    assert original["id"] in ids
    result = web.app.test_client().post("/api/ranking", json={"ids": ids, "top_k": 1})
    assert result.status_code == 200 and result.json["dates"] == 20


def test_snapshot_eviction_also_removes_screen_hit():
    first = first_row()
    for _ in range(63):
        last = first_row(symbols=["600000"], refresh=True)
    assert web.get_snapshot(first["id"]) is not None
    first_row(symbols=["600000"], refresh=True)
    assert web.get_snapshot(first["id"]) is None
    assert web.get_snapshot(last["id"]) is not None
    assert first_row()["id"] != first["id"]
