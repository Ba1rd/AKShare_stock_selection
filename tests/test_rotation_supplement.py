"""辅助数据的停牌、退市和除权时点。"""

import json

import pandas as pd
import pytest

from research.rotation.supplement import align, compare, history, risk_events


def quote(day, price, change, volume="20"):
    return [day, price, price, change, "0%", price, price, volume, "0", "0%"]


DATES = pd.to_datetime(["2025-02-13", "2025-02-14", "2025-02-17"])
ITEMS = [quote("2025-02-17", "8.88", "-0.01"), quote("2025-02-13", "10", "0.25")]


def blob(symbol="600187", items=ITEMS):
    body = json.dumps([dict(code="cn_" + symbol, status=0, hq=items)])
    return ("historySearchHandler(" + body + ")").encode()


def frame():
    return pd.DataFrame({"date": DATES[[0, 2]], "volume": [20.17, 20.01]})


def example():
    return align(history(blob(), "600187"), frame(), DATES, [("2025-02-17", 1)])


def test_reference_price_comes_from_same_day_ex_rights_change_and_shared_halt():
    t = example()
    assert t.date.tolist() == DATES.tolist()
    assert t.tradestatus.tolist() == [1, 0, 1]
    assert t.preclose.tolist() == [9.75, 10.0, 8.89]
    assert t.close.tolist() == [10.0, 10.0, 8.88]
    assert t.volume.tolist() == [2017, 0, 2001]
    assert t.isST.tolist() == [0, 0, 1]


def test_symbol_move_and_invalid_payload():
    with pytest.raises(ValueError, match="代码"):
        history(blob(), "600188")
    with pytest.raises(ValueError, match="代码"):
        history(blob("302132"), "300114")
    rows = history(blob("302132", ITEMS[:1]), "300114") + history(blob("300114", ITEMS[1:]), "300114")
    assert len(rows) == 2
    with pytest.raises(ValueError):
        history(blob(items=[]), "600187")


def test_reject_one_sided_gap_and_double_count_and_wrong_volume():
    bars = history(blob(), "600187")
    for bad in [bars[:1], bars + bars[:1]]:
        with pytest.raises(ValueError, match="交易日"):
            align(bad, frame(), DATES, [])
    with pytest.raises(ValueError, match="成交量"):
        align(bars, frame().assign(volume=400), DATES, [])
    with pytest.raises(ValueError, match="首日"):
        align(bars, frame(), DATES.insert(0, pd.Timestamp("2025-02-12")), [])


def test_crosscheck_rejects_trading_price_or_status_drift():
    t = example()
    assert compare(t, t.iloc[1:]) == 1
    for key in ("isST", "preclose", "open", "tradestatus"):
        b = t.copy()
        b.loc[2, key] = 0
        with pytest.raises(ValueError, match=key):
            compare(t, b)


def test_risk_events_have_effective_dates_and_coverage():
    r = risk_events()
    assert len(r) == 1010
    assert ("2026-05-06", 1) in r["600187"]
    assert ("2026-07-01", 0) in r["600892"]
    assert ("2022-06-02", 0) in r["002323"]
    assert ("2026-04-30", 1) in r["002323"]
    assert ("2026-03-20", 0) in r["300391"]
    assert r["300114"] == []


def test_vendor_terminal_placeholder_only_on_nontrading_delisting_date():
    t = example()
    r = t.copy()
    r.loc[2, "tradestatus"] = 0
    assert compare(t.iloc[:2], r, end="2025-02-17") == 1
    with pytest.raises(ValueError, match="摘牌"):
        compare(t.iloc[:2], t, end="2025-02-17")
    with pytest.raises(ValueError, match="日期"):
        compare(t.iloc[:2], r)


def test_single_exchange_day_hole_requires_matching_neighbor_quotes():
    from research.rotation.supplement import reconcile

    adjacent = [quote("2025-02-06", "3.47", "0.06"), quote("2025-01-27", "3.4", "0.03")]
    t = history(blob("601188", adjacent), "601188")
    raw = {
        "code": 0,
        "data": {
            "sh601188": {
                "day": [
                    ["2025-01-27", "3.4", "3.4", "3.4", "3.4", "20"],
                    ["2025-02-05", "3.42", "3.41", "3.43", "3.37", "145858"],
                    ["2025-02-06", "3.47", "3.47", "3.47", "3.47", "20"],
                ]
            }
        },
    }
    combined = reconcile(t, raw)
    day = next(k for k in combined if k[0] == "2025-02-05")
    assert day == ("2025-02-05", 3.42, 3.43, 3.37, 3.41, 3.40, 145858)
    assert reconcile(combined, raw) == combined
    raw["data"]["sh601188"]["day"][1][2] = "3.42"
    with pytest.raises(ValueError, match="不符"):
        reconcile(t, raw)


def test_halt_spanning_start_requires_price_from_previous_session():
    dates = pd.to_datetime(["2021-11-01", "2021-11-02"])
    data = [quote("2021-11-02", "11.0", "1.0"), quote("2021-10-29", "10.0", "0")]
    hfq = pd.DataFrame({"date": pd.to_datetime(["2021-10-29", "2021-11-02"]), "volume": [20.0, 20.0]})
    ok = align(history(blob(items=data), "600187"), hfq, dates, [])
    assert ok.tradestatus.tolist() == [0, 1]
    assert ok.close.tolist() == [10.0, 11.0]
    with pytest.raises(ValueError, match="首日"):
        align(history(blob(items=data), "600187"), hfq.iloc[1:], dates, [])


def test_repeatable_source_split_for_adjusted_and_raw_feeds():
    from research.rotation.supplement import split

    primary, adjusted, overlaps = split()
    assert len(primary) == 1140 and len(overlaps) == 127
    assert set(overlaps) == set(sorted(primary)[::9])
    assert len(adjusted) == 2147 and {"000982", "600595", "600811"}.isdisjoint(adjusted)
    assert "601188" in adjusted


def test_core_download_routing_is_reproducible(tmp_path, monkeypatch):
    from research.rotation import supplement as src

    history = []
    monkeypatch.setattr(src.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(src, "raw", lambda out, syms: history.append(("basic", len(syms))))
    monkeypatch.setattr(src, "fallback", lambda out, syms: history.append(("alt", len(syms))))
    monkeypatch.setattr(src, "price", lambda out, s: history.append(("standard", s)))
    src.capture_sources(tmp_path, "core")
    assert history == [("basic", 1140)]
    history.clear()
    src.capture_sources(tmp_path, "adjusted")
    assert history.count(("alt", 3)) == 1
    assert sum(x[0] == "standard" for x in history) == 2147 + 5
    assert ("standard", "600595") not in history
