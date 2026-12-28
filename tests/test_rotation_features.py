import numpy as np
import pandas as pd
import pytest

from research.feeds import write_table
from research.rotation.execution import Tape
from research.rotation.panel import column, raw_checked
from research.rotation.features import indicators, classify, market_frame, exposure_state
from signals import ETFS


def example():
    ts = pd.bdate_range("2024-01-02", periods=5)
    d = pd.DataFrame(
        dict(
            date=ts,
            open=10,
            close=10,
            high=10,
            low=10,
            preclose=10,
            volume=[100, None, 200, 300, None],
            tradestatus=[1, 0, 1, 1, 0],
            isST=0,
        )
    )
    return ts, d


def test_bar_gaps_and_nontrading_volume(tmp_path):
    ts, d = example()
    p = tmp_path / "daily.csv"
    write_table(p, d, "test")
    f = raw_checked(p)
    assert f.volume.tolist() == [100, 0, 200, 300, 0]
    a = column(f, ts, "2024-01-02", "2024-01-08")
    assert a["dead"].tolist() == [False] * 4 + [True]
    assert a["trading"].tolist() == [True, False, True, True, False]
    assert a["open"].tolist() == [1000, 1000, 1000, 1000, 0]
    with pytest.raises(ValueError, match="缺失"):
        column(f.drop(index=2), ts, "2024-01-02", "2024-01-08")
    d.loc[2, "volume"] = None
    write_table(p, d, "test")
    with pytest.raises(ValueError):
        raw_checked(p)
    p.write_bytes(b"")
    with pytest.raises(ValueError):
        raw_checked(p)


def test_listed_late_and_inconsistent_status():
    ts, d = example()
    d = d.iloc[2:4].copy()
    d.loc[2, "preclose"] = 0
    arr = column(d, ts, "2024-01-04", "2024-01-08")
    assert arr["pre"].tolist() == [0, 0, 1000, 1000, 0]
    d.loc[2, "tradestatus"] = 0
    with pytest.raises(ValueError):
        column(d, ts, "2024-01-04", "2024-01-08")


def synthetic(n):
    dates = pd.bdate_range("2022-01-10", periods=n)
    rng = np.random.default_rng(77)
    k = 16
    symbols = tuple(f"000{i:03d}" for i in range(k))
    close = np.rint(1000 * np.exp(rng.normal(0.001, 0.015, (n, k)).cumsum(axis=0))).astype("i4")
    close[130:133, 0] = [1100, 1210, 1331]
    close[129, 0] = 1000
    close[129:131, 1] = 1000
    close[130:132, 2] = [1000, 1100]
    prev = np.vstack([np.full((1, k), 1000), close[:-1]]).astype("i4")
    hi = np.maximum(close, prev)
    hi[130, 1] = 1100
    lo = np.minimum(close, prev)
    false = np.zeros_like(close, dtype=bool)
    tape = Tape(
        tuple(dates.strftime("%Y-%m-%d")),
        symbols,
        prev.copy(),
        close,
        prev,
        ~false,
        false.copy(),
        false.copy(),
    )
    tape.st[131, 2] = True
    tape.trading[130, 4] = False
    ctx = pd.DataFrame(
        dict(
            mkt_close=3000 + np.arange(n),
            mkt_ret20=0.01,
            mkt_ret1=0.001,
            style_spread=0.01,
            **{f"etf_{c}": 2 for c in ETFS},
        ),
        index=dates,
    )
    amount = pd.Series(np.full(n, 1e12), index=dates)
    return tape, hi, lo, np.full_like(close, 1000000), ctx, amount


def test_prefix_and_board_priority():
    a, b = synthetic(150), synthetic(160)
    f = indicators(*a[:5])
    g = indicators(*b[:5])
    for field in f:
        np.testing.assert_allclose(f[field], g[field][:150], equal_nan=True, err_msg=field)
    assert f["streak"][132, 0] == 3
    assert f["board_tier"][130, 0] == 0 and f["board_tier"][130, 1] == 1
    assert not f["eligible"][130, 4] and not f["eligible"][131, 2]
    market = market_frame(f, *a[4:])
    pd.testing.assert_frame_equal(market, market_frame(g, *b[4:]).iloc[:150])
    assert market["height"].iloc[132] == 3
    assert market["broken_rate"].iloc[130] == 0.5
    assert market["state"].iloc[-1] == "偏牛"


def test_exposure_not_decided_by_turnover():
    a = synthetic(150)
    f = indicators(*a[:5])
    base = market_frame(f, *a[4:])
    a[-1].iloc[-5:] = 0.6e12
    quiet = market_frame(f, *a[4:])
    assert quiet["persistent"].iat[-1] == "缩量"
    for key in ("quant_state", "pressure", "etf_vote", "relay", "state"):
        pd.testing.assert_series_equal(base[key], quiet[key])
    assert classify(pd.Series([0.85, 0.851, 1.149, 1.15, np.nan])).tolist() == [
        "缩量",
        "正常",
        "正常",
        "放量",
        "未知",
    ]
    assert exposure_state(1, -1, 1) == "偏牛"
    assert exposure_state(-1, 1, -1) == "偏熊"
    assert exposure_state(0, -1, 1) == "震荡"
