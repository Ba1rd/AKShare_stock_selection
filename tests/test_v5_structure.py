import numpy as np
import pandas as pd
import pytest

from research.structure import Candle, absorb, Point, accept, center, wave, scan, summarize


def test_inclusion_uses_prior_trend_and_keeps_extreme_date():
    a = Candle("2", 12, 8)
    b = Candle("3", 11, 9)
    assert absorb(a, b, 1) == Candle("3", 12, 9, "2", "3")
    assert absorb(a, b, -1) == Candle("3", 11, 8, "3", "2")
    assert absorb(a, Candle("4", 15, 10), 1) is None


def test_strokes_need_gap_alternation_and_swap_only_the_last_extreme():
    pts = [Point(0, "01", "02", 1, 20)]
    assert not accept(pts, Point(3, "04", "05", -1, 15))
    assert not accept(pts, Point(6, "07", "08", 1, 19))
    assert accept(pts, Point(7, "08", "09", 1, 21))
    assert not accept(pts, Point(11, "12", "13", -1, 22))
    assert accept(pts, Point(12, "13", "14", -1, 16))
    assert pts[-2].price == 21 and pts[-1].price == 16
    assert center([0, 4, 1, 5]) == (1, 4)
    assert center([0, 2, 1, 2, 3, 4]) is None
    assert center([0, 2, 1, 5, 4]) is None


def test_impulse_candidates_reject_overlap_short_third_and_invalidation():
    y = [10, 14, 12, 20, 17, 23]
    assert wave(y, 22) == "向上五浪候选"
    assert wave([50 - i for i in y], 28) == "向下五浪候选"
    assert wave(y + [19, 21, 16], 17) == "上行五浪后ABC候选"
    assert wave(y + [19, 24, 16], 16) != "上行五浪后ABC候选"
    assert wave([10, 14, 9, 20, 17, 23], 22) == "未确认"
    assert wave([10, 14, 12, 20, 14, 23], 22) == "未确认"
    assert wave([10, 18, 16, 20, 19, 28], 27) == "未确认"
    assert wave(y, 24) == "未确认"
    assert wave(y, 9) == "未确认"


def test_delayed_confirmation_prefix_invariance_and_end_censoring():
    d = pd.bdate_range("2024-01-01", periods=120)
    v = np.interp(np.arange(len(d)), np.arange(0, 120, 6), [20, 10, 14, 12, 20, 17, 23, 19, 21, 16] * 2)
    bars = pd.DataFrame({"high": v + 0.5, "low": v - 0.5, "close": v}, index=d)
    a = scan(bars)
    assert a.iloc[6].pivots == 0
    assert a.iloc[7].pivots == 1 and a.iloc[7].pivot == str(d[6].date())
    assert a.iloc[7].known == str(d[7].date())
    assert a.iloc[37].elliott == "向上五浪候选"
    assert a.iloc[37].chan == "中枢上方"
    for cut in (6, 7, 12, 37, 38, 55, 63, 79):
        pd.testing.assert_frame_equal(a.iloc[:cut], scan(bars.iloc[:cut]), check_dtype=False)
    r = summarize(a, bars.close)
    assert sum(t["days"] for t in r["chan"].values()) == 120
    assert sum(t["n20"] for t in r["chan"].values()) == 100
    assert "close20" not in a
    with pytest.raises(ValueError):
        scan(bars.iloc[::-1])


def test_break_of_last_extreme_invalidates_candidate_until_new_pivot():
    d = pd.bdate_range("2024-01-01", periods=41)
    v = np.interp(
        np.arange(len(d)),
        [0, 6, 12, 18, 24, 30, 36, 37, 38, 39, 40],
        [20, 10, 14, 12, 20, 17, 23, 21, 19, 24, 22],
    )
    df = pd.DataFrame({"high": v + 0.5, "low": v - 0.5, "close": v}, index=d)
    # 收盘破位后仍在同一合并 K 线内，收盘回到原区间不能复活旧波浪。
    df.loc[d[-1], ["high", "low"]] = [24.4, 21]
    df.loc[d[-2], "low"] = 20
    out = scan(df)
    assert out.iloc[-3].elliott == "向上五浪候选"
    assert out.iloc[-2].elliott == "未确认"
    assert out.iloc[-1].path == out.iloc[-2].path
    assert out.iloc[-1].elliott == "未确认"
