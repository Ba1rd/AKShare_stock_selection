import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import evaluate_predictor as evaluator
from predictor import Predictor


@pytest.fixture
def prices():
    i = np.arange(44)
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=44),
        "close": 10 + i % 2, "high": 12, "low": 9, "volume": 100 + i,
    })


def test_expanding_training_matches_live_predictions_at_each_cutoff(prices):
    featured = Predictor().add_features(prices)
    result = evaluator.walk_forward(featured, periods=3)
    json.dumps(result, allow_nan=False)
    assert result["count"] == 3
    records = result["records"]
    assert [r["date"] for r in records] == ["2026-02-10", "2026-02-11", "2026-02-12"]
    assert [r["actual"] for r in records] == [1, 0, 1]
    # 训练集上涨数分别为 10/20、11/21、11/22，平票按未上涨处理。
    assert result["baseline"] == 0
    for end, record in enumerate(records, start=41):
        live = Predictor()
        prefix = live.add_features(prices.iloc[:end])
        live.fit(prefix)
        assert record["score"] == live.predict(prefix)
    up1, down, up2 = [r["score"] for r in records]
    assert result["accuracy"] == ((up1 > 0.5) + (down <= 0.5) + (up2 > 0.5)) / 3
    assert result["brier"] == pytest.approx(((1-up1)**2 + down**2 + (1-up2)**2) / 3)


def test_periods_selects_only_the_latest_known_outcomes(prices):
    features = Predictor().add_features(prices)
    result = evaluator.walk_forward(features, periods=1)
    assert result["count"] == 1
    assert result["records"][0]["date"] == "2026-02-12"
    assert evaluator.walk_forward(features)["count"] == 3


def test_no_metrics_without_evaluable_samples(prices):
    for frame in [prices.iloc[:20], prices.iloc[:41], prices.assign(close=10)]:
        result = evaluator.walk_forward(Predictor().add_features(frame))
        assert result["count"] == 0
        assert result["records"] == []
        assert result["accuracy"] is result["baseline"] is result["brier"] is None


def test_batch_continues_after_bad_symbol_and_reports_real_sample_count(
    prices, tmp_path, monkeypatch, capsys
):
    def fetch_daily(symbol):
        if symbol == "000001":
            raise ValueError("行情不可用")
        return prices

    monkeypatch.setitem(sys.modules, "market", SimpleNamespace(fetch_daily=fetch_daily))
    codes = tmp_path / "codes.txt"
    codes.write_text("000001\n600000\n", encoding="utf-8")
    evaluator.main(["--file", str(codes), "--stocks", "2", "--periods", "2"])
    text = capsys.readouterr().out
    assert "000001" in text and "行情不可用" in text
    assert "600000" in text and "总样本数 2" in text


def test_reordered_feature_rows_cannot_train_on_future_dates(prices):
    features = Predictor().add_features(prices)
    with pytest.raises(ValueError):
        evaluator.walk_forward(features.iloc[::-1])


def test_outcome_must_be_binary_even_when_not_in_training_set(prices):
    features = Predictor().add_features(prices)
    features.loc[22, "target_up_next"] = 1.9
    with pytest.raises(ValueError):
        evaluator.walk_forward(features, periods=1)


def test_baseline_reports_hits_when_majority_class_wins(prices):
    prices.loc[43, "close"] = prices.loc[42, "close"]
    features = Predictor().add_features(prices)
    result = evaluator.walk_forward(features, periods=1)
    assert result["baseline"] == 1.0
    assert result["records"][0]["baseline_up"] == 0


def test_empty_batch_distinguishes_missing_data_from_zero_accuracy(tmp_path, capsys):
    codes = tmp_path / "empty.txt"
    codes.write_text("", encoding="utf-8")
    evaluator.main(["--file", str(codes)])
    text = capsys.readouterr().out
    assert "总样本数 0" in text and "无可评估样本" in text
    assert "%" not in text


def test_outcome_dates_use_next_observation_not_calendar_arithmetic(prices):
    prices.date = pd.bdate_range("2026-01-01", periods=len(prices))
    prices.loc[43, "date"] += pd.Timedelta(days=8)
    data = Predictor().add_features(prices)
    result = evaluator.walk_forward(data)
    assert result["records"][-1]["next_date"] == prices.date.iloc[-1].date().isoformat()
    assert result["records"][-1]["date"] == prices.date.iloc[-2].date().isoformat()
    assert result["brier_prior"] == pytest.approx((.5**2 + (11 / 21)**2 + .5**2) / 3)


def test_caller_edits_cannot_change_cached_scores(prices):
    featured = Predictor().add_features(prices)
    calc = evaluator.SnapshotEvaluation()
    expected = evaluator.walk_forward(featured, 3)
    for _ in range(2):
        result = calc.run(featured, 3)
        assert result == expected
        result["records"][0]["score"] = 42
    assert calc.run(featured, 3) == expected


def test_horizon_extension_reuses_exactly_the_overlap(prices, monkeypatch):
    featured = Predictor().add_features(prices)
    calc = evaluator.SnapshotEvaluation()
    trained = []
    fit = Predictor.fit

    def count(self, frame):
        trained.append(len(frame))
        fit(self, frame)

    monkeypatch.setattr(Predictor, "fit", count)
    last = calc.run(featured, 1)
    longer = calc.run(featured, 3)
    assert last["records"] == longer["records"][-1:]
    assert calc.run(featured, 1) == last
    assert sorted(trained) == [20, 21, 22]
