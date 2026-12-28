import numpy as np
import pandas as pd
import pytest

from predictor import Predictor


@pytest.fixture
def prices():
    i = np.arange(60, dtype=float)
    close = 10 + i % 3
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=60),
        "close": close, "high": close + 1, "low": close - 1, "volume": 100 + i,
    })


def test_last_day_is_for_inference_and_only_known_labels_are_fitted(prices):
    model = Predictor()
    features = model.add_features(prices)
    assert len(features) == 40
    assert features.date.iloc[-1] == pd.Timestamp("2026-03-01")
    assert features.target_up_next.count() == 39
    assert pd.isna(features.target_up_next.iloc[-1])
    assert features.target_up_next.iloc[-4:-1].tolist() == [0, 1, 1]

    model.fit(features)
    assert model.model.get_booster().num_features() == len(model.feature_cols)
    assert "target_up_next" not in model.feature_cols
    assert "close_next" not in model.feature_cols
    score = model.predict(features)
    assert isinstance(score, float) and 0 <= score <= 1

    known_only = Predictor()
    known_only.fit(features.iloc[:-1])
    assert known_only.predict(features) == score


def test_prefix_features_do_not_see_future_or_depend_on_unrelated_columns(prices):
    model = Predictor()
    full = model.add_features(prices)
    prefix = model.add_features(prices.iloc[:45].assign(unrelated=np.nan))
    model.fit(full)
    assert len(prefix) == 25
    pd.testing.assert_frame_equal(
        full[model.feature_cols].iloc[:25], prefix[model.feature_cols]
    )


def test_predict_only_reads_latest_named_features(prices):
    model = Predictor()
    features = model.add_features(prices)
    model.fit(features)
    x = features[model.feature_cols[::-1]].copy()
    x.iloc[:-1] = np.nan
    assert model.predict(x) == model.predict(features)
    with pytest.raises(ValueError, match="rsi"):
        model.predict(x.rename(columns={"rsi": "unrelated"}))
    x.loc[x.index[-1], "rsi"] = np.inf
    with pytest.raises(ValueError):
        model.predict(x)


@pytest.mark.parametrize("column, bad", [
    ("close", np.nan), ("close", np.inf), ("close", 0), ("volume", np.inf),
])
def test_invalid_latest_input_cannot_fall_back_to_previous_day(prices, column, bad):
    prices.loc[59, column] = bad
    with pytest.raises(ValueError):
        Predictor().add_features(prices)


def test_volume_is_optional_and_zero_volume_does_not_create_infinities(prices):
    model = Predictor()
    no_volume = model.add_features(prices.drop(columns="volume"))
    model.fit(no_volume)
    assert 0 <= model.predict(no_volume) <= 1

    prices.loc[53:58, "volume"] = 0
    features = model.add_features(prices)
    assert len(features) == 40
    assert np.isfinite(features[["vol_change_1d", "vol_ma_ratio"]]).all().all()
    model.fit(features)
    with pytest.raises(ValueError):
        model.predict(no_volume)


def test_flat_prices_have_neutral_indicators_and_cannot_train_one_class(prices):
    features = Predictor().add_features(prices.assign(close=10.0))
    assert len(features) == 40
    assert (features.rsi == 50).all()
    assert (features.b_percent == 0.5).all()
    assert features.target_up_next.dropna().tolist() == [0] * 39
    with pytest.raises(ValueError):
        Predictor().fit(features)


def test_at_least_twenty_known_labels_needed_and_failed_refit_clears_model(prices):
    model = Predictor()
    features = model.add_features(prices.iloc[:41])
    model.fit(features)
    with pytest.raises(ValueError, match="20"):
        model.fit(model.add_features(prices.iloc[:40]))
    with pytest.raises(RuntimeError):
        model.predict(features)


def test_rejects_out_of_order_prices(prices):
    with pytest.raises(ValueError):
        Predictor().add_features(prices.iloc[::-1])


def test_numeric_trade_dates_are_not_reinterpreted_as_nanoseconds(prices):
    prices["date"] = prices.date.dt.strftime("%Y%m%d").astype(int)
    features = Predictor().add_features(prices)
    assert features.date.iloc[-1] == pd.Timestamp("2026-03-01")


def test_regularized_trees_limit_complexity_but_can_split_short_histories(prices):
    model = Predictor()
    model.fit(model.add_features(prices))
    params = model.model.get_params()
    assert params["max_depth"] == 2
    assert params["n_estimators"] == 40
    assert params["reg_lambda"] == 10
    assert params["min_child_weight"] == 1
    large = pd.concat([prices.drop(columns="date")] * 10, ignore_index=True)
    model.fit(model.add_features(large))
    assert model.model.get_params()["min_child_weight"] == 20
