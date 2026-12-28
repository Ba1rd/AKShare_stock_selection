import json

import numpy as np
import pandas as pd
import pytest

import signals as sig


def bars(n=100, slope=1, volume=100):
    return pd.DataFrame({
        "date": pd.bdate_range("2022-01-03", periods=n),
        "close": 500.0 + np.arange(n) * slope,
        "volume": float(volume),
    })


def refs(n=100, slope=1):
    return {sig.INDEX: bars(n, slope), **{
        code: bars(n, i) for code, i in zip(sig.ETFS, (3, 1, 0, -2))
    }}


@pytest.mark.parametrize("last,label", [(150, "放量"), (149, "常量"), (71, "常量"), (70, "缩量")])
def test_volume_compares_to_twenty_prior_days_and_never_to_itself(last, label):
    data = bars(22)
    data.loc[0, "volume"] = 50000
    data.loc[21, "volume"] = last
    features = sig.enrich(data)
    assert features.vol_ratio20.iloc[-1] == pytest.approx(last / 100)
    assert features.vol_trend.iloc[-1] == pytest.approx((400 + last) / 500)
    assert features.signed_volume.iloc[-1] == pytest.approx(last / 100 - 1)
    info = sig.describe(features)["volume"]
    assert info["state"] == label and info["direction"] == "上涨"
    assert info["previous_mean"] == 100


def test_volume_is_unknown_when_reference_is_zero_short_or_absent():
    for data in (bars(21, volume=0), bars(20), bars().drop(columns="volume")):
        detail = sig.describe(sig.enrich(data))
        assert detail["volume"]["ratio"] is None
        assert detail["volume"]["state"] == "未知"
        assert detail["market"]["state"] == "未知"
        assert len(detail["etfs"]) == 4
        json.dumps(detail, allow_nan=False)


@pytest.mark.parametrize("slope,regime", [(1, "偏牛"), (-1, "偏熊"), (0, "震荡")])
def test_regime_requires_sixty_sessions_and_all_three_conditions(slope, regime):
    frame = sig.enrich(bars(), sig.context_frame(refs(slope=slope)))
    assert sig.describe(frame.iloc[:59])["market"]["state"] == "未知"
    assert sig.describe(frame.iloc[:60])["market"]["state"] == regime
    data = refs()
    data[sig.INDEX].loc[99, "close"] = 575  # > MA60 但 20 日收益转负
    assert sig.describe(sig.enrich(bars(), sig.context_frame(data)))["market"]["state"] == "震荡"


def test_scores_explain_each_fund_and_respect_strict_thresholds():
    row = sig.describe(sig.enrich(bars(), sig.context_frame(refs())))
    assert [r["symbol"] for r in row["etfs"]] == ["510050", "510300", "510500", "512100"]
    assert [r["score"] for r in row["etfs"]] == [3, 2, -1, -3]
    assert [r["state"] for r in row["etfs"]] == ["偏强", "偏强", "中性", "偏弱"]
    assert row["etfs"][0]["volume_ratio"] == 1
    assert row["etfs"][1]["excess20"] == pytest.approx(0)
    assert row["etfs"][3]["drawdown20"] == pytest.approx(302 / 340 - 1)
    assert row["etfs"][0]["drawdown20"] == 0
    assert sig.vote(pd.Series([.01 + 1e-16, -.01, .0101, -.0101]), .01).tolist() == [0, 0, 1, -1]
    json.dumps(row, allow_nan=False)


def test_no_date_fills_or_lost_stock_observations():
    data = refs()
    data["510300"] = data["510300"].drop(index=[54, 99])
    f = sig.enrich(bars(), sig.context_frame(data))
    assert len(f) == 100 and f.date.equals(bars().date)
    assert f.etf_510300.iloc[54:75].isna().all()
    assert f.etf_510300.iloc[75] == 2
    row = sig.describe(f)
    assert row["etfs"][1]["score"] is None
    assert row["etfs"][0]["score"] == 3
    assert row["etfs"][1]["state"] == "未知"
    assert row["market"]["state"] == "偏牛"


def test_suspended_stock_relative_return_uses_same_start_and_end():
    stocks = bars().drop(index=[84]).reset_index(drop=True)
    f = sig.enrich(stocks, sig.context_frame(refs()))
    assert f.relative20.iloc[-1] == pytest.approx(0)
    assert f.mkt_ret20.iloc[-1] == pytest.approx(599 / 579 - 1)
    assert f.style_spread.iloc[-1] == pytest.approx(302 / 342 - 797 / 737)


def test_future_rows_do_not_alter_history_even_when_reference_ends_later():
    long = sig.enrich(bars(), sig.context_frame(refs()))
    short = sig.enrich(bars(68), sig.context_frame(refs(68)))
    pd.testing.assert_frame_equal(long.iloc[:68], short)
    assert sig.describe(short) == sig.describe(sig.enrich(bars(68), sig.context_frame(refs())))


def test_bad_reference_dates_cannot_silently_change_join():
    source = refs()
    source["510050"].loc[57, "date"] = source["510050"].date.iloc[56]
    with pytest.raises(ValueError):
        sig.context_frame(source)


@pytest.mark.parametrize("previous,current,expected", [(3., 2.1, "缩量"), (2.2, 3.3, "放量"),
                                                        (100., 70.000001, "常量")])
def test_decimal_lots_at_volume_boundaries(previous, current, expected):
    data = bars(21, volume=previous)
    data.loc[20, "volume"] = current
    assert sig.describe(sig.enrich(data))["volume"]["state"] == expected
