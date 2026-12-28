import pandas as pd
import pytest

from market import demo_history, load_context
from predictor import Predictor
from research.scoring import MODELS, score_prices, bind_key


def test_v4_asof_parity_and_no_leak():
    bars = demo_history("600519","20260330")
    ctx = load_context("20260330","demo")
    start = bars.date.iloc[-5]
    out = score_prices(bars, ctx, start)
    assert MODELS == ("legacy", "market@35", "full@35")
    assert len(out) == 5 and out.date.iloc[-1] == bars.date.iloc[-1]
    for i, (_, row) in enumerate(out.iterrows()):
        prefix = bars.iloc[:len(bars)-4+i]
        for name in MODELS:
            model = Predictor.from_name(name)
            f = model.add_features(prefix,ctx.loc[:row.date])
            model.fit(f)
            assert row[name] == model.predict(f)
            assert row[name+"_n"] == model.samples
    pd.testing.assert_frame_equal(out.iloc[:2], score_prices(bars.iloc[:-3],ctx,start))


def test_removed_day_is_absent_and_missing_fund_keeps_next_stock_target():
    bars = demo_history("600519","20260330")
    ctx = load_context("20260330","demo")
    start = bars.date.iloc[-6]
    ctx.loc[bars.date.iloc[-4],"etf_510050"] = float("nan")
    bars = bars.drop(bars.index[-3])
    out = score_prices(bars,ctx,start)
    assert len(out)==4
    assert out["full@35_n"].iloc[-1] == len(bars)-61
    day = out.date.iloc[-2]
    m = Predictor.from_name('full@35')
    f = m.add_features(bars[bars.date <= day],ctx)
    m.fit(f)
    assert out["full@35"].iloc[-2]==m.predict(f)


def test_cache_bound_to_all_input_series_and_training_settings():
    key = bind_key('abc', ['A','B'], '1')
    assert key != bind_key('abc',['A','B2'],'1')
    assert key != bind_key('a',['A','B'],'1')
    assert key != bind_key('abc',['A','B'],'2')
    assert key == bind_key('abc',['A','B'],'1')


def test_no_valid_window_does_not_fabricate_score():
    with pytest.raises(ValueError):
        score_prices(demo_history("600519","20260330"),load_context("20260330","demo"),"2027-01-01")
