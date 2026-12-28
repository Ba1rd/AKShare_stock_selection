import pandas as pd
import pytest

import market


def quote(day="2025-02-05"):
    return pd.DataFrame({"date": [day], "open": [2], "close": [2], "high": [3],
                         "low": [1], "volume": [1000]})


def test_etf_is_post_adjusted_and_index_is_unadjusted_on_the_correct_exchange(monkeypatch):
    def get(symbol, start_date, end_date, adjust):
        assert (symbol, adjust) in {("sh000300", ""), ("sh512100", "hfq")}
        assert (start_date, end_date) == ("20250201", "20250205")
        return pd.concat([quote(), quote("2025-02-06")])

    monkeypatch.setattr(market.ak, "stock_zh_a_hist_tx", get)
    for code in ("000300", "512100"):
        frame = market.fetch_reference(code, "20250201", "20250205")
        assert frame.volume.tolist() == [10]
        assert frame.attrs["source"] == "腾讯证券"
    with pytest.raises(ValueError):
        market.fetch_reference("600000")
    with pytest.raises(ValueError):
        market.validate_symbol("510050")


def test_etf_fallback_retains_price_basis_and_lot_unit(monkeypatch):
    monkeypatch.setattr(market.ak, "stock_zh_a_hist_tx", lambda **k: pd.DataFrame())

    def fallback(symbol, adjust, **options):
        assert symbol == "510300" and adjust == "hfq" and options["period"] == "daily"
        return pd.DataFrame({"日期": ["2025-02-05"], "开盘": [4.2], "收盘": [4.5],
                             "最高": [4.6], "最低": [4], "成交量": [200]})

    monkeypatch.setattr(market.ak, "fund_etf_hist_em", fallback)
    data = market.fetch_reference("510300", "20250203", "20250205")
    assert data.attrs["source"] == "东方财富" and data.volume.tolist() == [200]


def test_demo_context_is_offline_deterministic_and_contains_each_approved_series(monkeypatch):
    monkeypatch.setattr(market, "fetch_reference", lambda *a, **k: pytest.fail("network"))
    c = market.load_context("20250205", "demo")
    assert c.index.max() == pd.Timestamp("2025-02-05")
    assert set(c.attrs["sources"]) == {"000300", "510050", "510300", "510500", "512100"}
    assert set(c.attrs["sources"].values()) == {"离线演示"}
    assert c.iloc[-1].notna().all()
    pd.testing.assert_frame_equal(c, market.load_context("20250205", "demo"))
    with pytest.raises(ValueError):
        market.load_context("20250205", "oops")


def test_partial_failure_does_not_synthesize_reference_or_expose_request(monkeypatch):
    def get(code, **options):
        if code == "510300":
            raise RuntimeError("private upstream url")
        data = market.demo_history("000001", "20250205")
        data.attrs["source"] = "测试接口"
        return data

    monkeypatch.setattr(market, "fetch_reference", get)
    c = market.load_context("20250205", "live")
    assert c.etf_510300.isna().all()
    assert c.etf_510050.notna().any()
    assert "510300" in str(c.attrs["issues"]) and "private" not in str(c.attrs)
    assert set(c.attrs["sources"].values()) == {"测试接口"}


def test_all_sources_failed_returns_explicitly_empty_context(monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("temporarily unavailable")

    monkeypatch.setattr(market, "fetch_reference", fail)
    c = market.load_context("20250205", "live")
    assert c.empty and len(c.attrs["issues"]) == 5
