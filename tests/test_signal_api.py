import json

import pytest

import app as web
import market
from evaluate_predictor import walk_forward
from predictor import Predictor
from signals import ETFS


def screen(**kwargs):
    data = {"symbols": ["000001", "600519"], "end": "2026-06-10", "mode": "demo"}
    return web.app.test_client().post("/api/screen", json={**data, **kwargs})


def test_api_defaults_match_legacy_but_include_market_evidence():
    reply = screen().json
    assert not reply["errors"]
    json.dumps(reply, allow_nan=False)
    assert reply["model"] == "legacy"
    ctx = market.load_context("20260610", "demo")
    for r in reply["rows"]:
        bars = market.demo_history(r["symbol"], "20260610")
        p = Predictor()
        f = p.add_features(bars)
        p.fit(f)
        assert r["model"] == "legacy" and r["score"] == p.predict(f)
        assert r["samples"] == p.samples
        detail = r["signals"]
        assert detail["volume"]["ratio"] == pytest.approx(bars.volume.iloc[-1] / bars.volume.iloc[-21:-1].mean())
        assert detail["market"]["close"] == ctx.iloc[-1].mkt_close
        assert [row["symbol"] for row in detail["etfs"]] == list(ETFS)


@pytest.mark.parametrize("model", ["unknown", [], None, "", "full@100"])
def test_invalid_model_is_rejected_before_market_access(model, monkeypatch):
    monkeypatch.setattr(web, "demo_history", lambda *a, **kw: pytest.fail("download before validation"))
    assert screen(model=model).status_code == 400


def test_model_is_part_of_cache_and_ranking_and_walk_forward():
    legacy = screen().json["rows"]
    full = screen(model="full@35").json["rows"]
    assert len(full) == 2 and all(not r["cached"] for r in full)
    assert all(r["cached"] for r in screen(model="full@35").json["rows"])
    a = next(r for r in legacy if r["symbol"] != full[0]["symbol"])
    client = web.app.test_client()
    assert client.post("/api/ranking", json=dict(ids=[a["id"], full[0]["id"]], top_k=1)).status_code == 400
    row = full[0]
    bars = market.demo_history(row["symbol"], "20260610")
    p = Predictor("full", .35)
    f = p.add_features(bars, market.load_context("20260610", "demo"))
    p.fit(f)
    assert row["score"] == p.predict(f) and row["samples"] == p.samples == 240
    output = client.post("/api/evaluate", json={"id": row["id"]}).json
    assert output == walk_forward(f, 20)


def test_context_load_is_shared_and_refresh_invalidates_model_cache(monkeypatch):
    loads = []

    def load(end, mode):
        loads.append((end, mode))
        return market.load_context(end, "demo")

    monkeypatch.setattr(web, "load_context", load)
    original = screen().json["rows"]
    assert len(loads) == 1
    screen(model="volume")
    assert len(loads) == 1
    screen(model="market", refresh=True)
    again = screen().json["rows"]
    assert len(loads) == 2
    assert {r["id"] for r in again}.isdisjoint(r["id"] for r in original)


def test_partial_reference_does_not_switch_model_or_poison_next_scan(monkeypatch):
    ok = market.load_context("20260610", "demo")
    missing = ok.copy()
    missing.loc[missing.index[-1], "etf_512100"] = float("nan")
    missing.attrs["issues"] = ["512100 参考行情不可用"]
    with monkeypatch.context() as patch:
        patch.setattr(web, "load_context", lambda *a: missing)
        row = screen().json["rows"][0]
        assert row["signals"]["etfs"][-1]["state"] == "未知"
        assert row["signals"]["issues"]
        result = screen(model="full").json
        assert not result["rows"] and len(result["errors"]) == 2
    monkeypatch.setattr(web, "load_context", lambda *a: ok)
    assert all(not r["cached"] for r in screen().json["rows"])


def test_suspension_displays_only_reference_at_stock_cutoff(monkeypatch):
    short = market.demo_history("000001", "20260603")
    monkeypatch.setattr(web, "demo_history", lambda *a, **kw: short)
    r = screen(symbols=["000001"]).json["rows"][0]
    reference = market.load_context("20260610", "demo")
    assert r["date"] == "2026-06-03"
    assert r["signals"]["market"]["close"] == reference.loc["2026-06-03", "mkt_close"]


@pytest.mark.parametrize("delay", ["fund", "all", "gap"])
def test_delayed_reference_does_not_keep_yesterdays_partial_response(monkeypatch, delay):
    real_load = market.load_context
    monkeypatch.setattr(web, "load_context", real_load)
    monkeypatch.setattr(web, "fetch_daily", market.demo_history)
    monkeypatch.setattr(web, "fetch_quotes", lambda code, raw: raw)
    available = market.demo_history("600000", "20260610")

    def delayed(code, **kwargs):
        if delay == "all" or (delay == "fund" and code == "510300"):
            return available.iloc[:-1]
        if delay == "gap" and code == "510300":
            return available.drop(index=available.index[-6])
        return available

    monkeypatch.setattr(market, "fetch_reference", delayed)
    first = screen(mode="live").json["rows"][0]
    assert first["signals"]["etfs"][1]["state"] == "未知"
    assert first["signals"]["issues"]
    assert not screen(mode="live", model="full").json["rows"]
    monkeypatch.setattr(market, "fetch_reference", lambda *a, **kw: available)
    recovered = screen(mode="live", model="full").json
    assert not recovered["errors"]
    assert all(r["signals"]["etfs"][1]["score"] is not None for r in recovered["rows"])
    assert not screen(mode="live").json["rows"][0]["cached"]


def test_weekend_keeps_complete_friday_reference_cache():
    first = screen(end="2026-06-14").json["rows"][0]
    assert not first["signals"]["issues"]
    second = screen(end="2026-06-14").json["rows"][0]
    assert second["id"] == first["id"] and second["cached"]
