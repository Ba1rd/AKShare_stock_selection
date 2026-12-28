import numpy as np
import pandas as pd
import pytest

from evaluate_predictor import walk_forward
from predictor import Predictor
from signals import ETFS, INDEX, context_frame


def histories():
    x = np.arange(120)
    bars = pd.DataFrame(dict(date=pd.bdate_range("2024-01-01", periods=len(x)),
                             close=100 + x % 5 + np.sin(x), volume=100 + x))
    ref = context_frame({code: bars for code in (INDEX, *ETFS)})
    return bars, ref


@pytest.mark.parametrize("profile,size", [("legacy", 13), ("price", 8), ("volume", 11),
                                           ("market", 15), ("full", 20)])
def test_feature_allowlists_and_live_parity(profile, size):
    raw, ctx = histories()
    model = Predictor(profile=profile)
    f = model.add_features(raw, ctx)
    f["tempting_future_return"] = raw.close.pct_change().shift(-1)
    model.fit(f)
    assert len(model.feature_cols) == size
    assert "tempting_future_return" not in model.feature_cols
    assert "target_up_next" not in model.feature_cols
    if profile != "legacy":
        assert not {"ma_5", "ma_20", "vol_ma_5"} & set(model.feature_cols)
    if profile == "full":
        assert all("etf_" + s in model.feature_cols for s in ETFS)
    assert model.samples == (60 if profile in ("market", "full") else 99)
    records = walk_forward(f, periods=3)["records"]
    for end, row in enumerate(records, start=len(raw) - 3):
        past = model.add_features(raw.iloc[:end], ctx.iloc[:end])
        model.fit(past)
        assert row["score"] == model.predict(past)
        assert row["prior"] == model.prior
    assert len(records) == 3


@pytest.mark.parametrize("profile,weight", [("unknown", 1), ("full", 1.1), ("price", 0),
                                             ("volume", True), ("price", np.nan)])
def test_reject_unvalidated_model_options(profile, weight):
    with pytest.raises(ValueError):
        Predictor(profile, weight)


def test_shrinkage_is_applied_to_each_training_prefix_prior():
    raw, ctx = histories()
    model, base = Predictor("market", 0.35), Predictor("market")
    f = model.add_features(raw, ctx)
    model.fit(f)
    base.fit(f)
    assert model.prior == pytest.approx(f.iloc[39:-1].target_up_next.mean())
    assert model.predict(f) == pytest.approx(.35 * base.predict(f) + .65 * model.prior)
    records = walk_forward(f, periods=2)["records"]
    raw_records = walk_forward(base.add_features(raw, ctx), periods=2)["records"]
    for row, original in zip(records, raw_records):
        assert row["score"] == pytest.approx(.35 * original["score"] + .65 * row["prior"])


def test_reference_gap_does_not_change_label_horizon_or_extend_evaluation_window():
    raw, ctx = histories()
    ctx.loc[ctx.index[-3], "etf_510300"] = np.nan
    model = Predictor("full")
    f = model.add_features(raw, ctx)
    model.fit(f)
    assert model.samples == 59
    records = walk_forward(f, periods=3)["records"]
    assert len(records) == 2
    assert records[0]["date"] == str(raw.date.iloc[-4].date())
    assert records[0]["next_date"] == str(raw.date.iloc[-3].date())
    assert records[0]["actual"] == int(raw.close.iloc[-3] > raw.close.iloc[-4])
    assert records[1]["date"] == str(raw.date.iloc[-2].date())
    assert records[1]["prior"] == pytest.approx(f.iloc[39:-3].target_up_next.mean())


def test_no_fallback_to_previous_day_or_narrower_profile_when_reference_absent():
    raw, ctx = histories()
    model = Predictor("full")
    f = model.add_features(raw, ctx.iloc[:-1])
    model.fit(f)
    with pytest.raises(ValueError, match="最新|空值"):
        model.predict(f)
    with pytest.raises(ValueError, match="缺少"):
        model.fit(model.add_features(raw))
    with pytest.raises(RuntimeError):
        model.predict(f)


def test_legacy_score_unchanged_when_external_data_is_added():
    raw, ctx = histories()
    model = Predictor()
    a = model.add_features(raw)
    b = model.add_features(raw, ctx)
    assert walk_forward(a, 2) == walk_forward(b, 2)
    model.fit(a)
    expected = model.predict(a)
    model.fit(b)
    assert model.predict(b) == expected
