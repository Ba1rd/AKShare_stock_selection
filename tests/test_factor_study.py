import pytest

from study_stats import common_days, select, deployment, compare, split_reports, trial_names
from study_data import POOLS


def signal(date, next_date, actual, score, prior=.4):
    return dict(date=date, next_date=next_date, actual=actual, prior=prior,
                baseline_up=int(prior > .5), score=score)


def test_pairing_filters_by_outcome_date_and_all_symbols_and_profiles():
    a = signal("2023-12-29", "2024-01-02", 1, .7)
    b = signal("2024-01-02", "2024-01-03", 0, .2)
    c = signal("2024-12-31", "2025-01-02", 0, .6)
    r = {"legacy": {"a": [a, b, c], "b": [a, b, c]},
         "full": {"a": [a, b, c], "b": [a, {**b, "next_date": "2024-01-04"}, c]}}
    assert common_days(r, "2024-01-01", "2024-12-31") == [("2023-12-29", "2024-01-02")]
    assert common_days(r, "2025-01-01", "2025-12-31") == [("2024-12-31", "2025-01-02")]
    r["full"]["a"] = []
    with pytest.raises(ValueError, match="共同"):
        common_days(r, "2024-01-01", "2024-12-31")


def test_pairing_scores_all_candidates_on_identical_stock_dates_with_historical_priors():
    def records(s):
        return {str(i): [signal("2023-12-29", "2024-01-02", int(i < 3), s[i])] for i in range(4)}

    rows = {"legacy": records([.1, .3, .7, .6]), "price": records([.7, .7, .7, .1])}
    days = [("2023-12-29", "2024-01-02")]
    out, matched = compare(rows, days)
    assert out["price"]["count"] == 4
    assert out["price"]["top_rate"] == 1
    assert out["price"]["lift"] == pytest.approx(.25)
    assert out["price"]["brier"] == pytest.approx(.07)
    assert out["price@35"]["brier"] == pytest.approx((3 * (1 - .505)**2 + .295**2) / 4)
    assert out["price"]["baseline"] == pytest.approx(.25)
    assert out["price"]["brier_prior"] == pytest.approx(.31)
    assert len(matched["price@35"]["0"]) == 1


def summary(brier, lift=0.001, days=210):
    return dict(brier=brier, brier_prior=.249, lift=lift, dates=days)


def test_selection_requires_sufficient_samples_and_uses_predeclared_simplicity_rule():
    results = {name: summary(.252) for name in trial_names()}
    results.update({"legacy": summary(.241), "price@35": summary(.24508), "full": summary(.245)})
    assert select(results) == "price@35"
    results["price@35"] = summary(.24511)
    assert select(results) == "full"
    results["volume"]["dates"] = 179
    with pytest.raises(ValueError, match="180"):
        select(results)
    del results["volume"]
    with pytest.raises(ValueError):
        select(results)


def test_default_replacement_demands_selection_improvement_two_pool_wins_and_top_three():
    val = {name: summary(.252) for name in trial_names()}
    val["volume"] = summary(.247)
    holdouts = {p: {"legacy": summary(.25), "volume": summary(.248, .002)} for p in POOLS}
    assert deployment(val, holdouts)["default"] == "volume"
    holdouts["default"]["volume"]["dates"] = 199
    assert deployment(val, holdouts)["default"] == "legacy"
    holdouts["default"]["volume"] = summary(.250)
    assert deployment(val, holdouts)["default"] == "volume"
    holdouts["validation"]["volume"] = summary(.249)
    assert deployment(val, holdouts)["default"] == "legacy"
    holdouts["validation"]["volume"] = summary(.248, -.001)
    assert deployment(val, holdouts)["default"] == "legacy"
    holdouts["validation"]["volume"] = summary(.248, .003)
    val["legacy"] = summary(.246)
    assert deployment(val, holdouts)["default"] == "legacy"
    with pytest.raises(ValueError):
        deployment(val, {})


def test_stratification_uses_features_on_prediction_day_not_outcome():
    import pandas as pd
    from signals import ETFS

    bars = pd.DataFrame(dict(date=pd.to_datetime(["2024-01-02", "2024-01-03"]),
                             vol_ratio20=[2, .1], regime=[1, -1],
                             **{f"etf_{s}": [-2, 2] for s in ETFS}))
    rows = {"a": [signal("2024-01-02", "2024-01-03", 1, .6)]}
    result = split_reports(rows, {"a": bars})
    assert result["volume"]["放量"]["count"] == 1
    assert result["market"]["偏牛"]["up_rate"] == 1
    assert result["510050"]["偏弱"]["brier"] == pytest.approx(.16)
    assert "偏强" not in result["510050"]


def test_window_cuts_features_before_training_but_keeps_previous_year_prediction():
    import pandas as pd
    import numpy as np
    from factor_study import train_window
    from signals import ETFS, INDEX, context_frame

    dates = pd.bdate_range("2023-07-01", "2024-01-10")
    bars = pd.DataFrame(dict(date=dates, close=10 + np.arange(len(dates)) % 2, volume=130))
    references = context_frame({s: bars for s in (INDEX, *ETFS)})
    _, frame, models = train_window("000001", bars, references, "2024-01-01", "2024-01-03")
    assert frame.date.max() == pd.Timestamp("2024-01-03")
    assert all(len(rows) == 3 for rows in models.values())
    assert models["full"][0]["date"] == "2023-12-29"
    assert models["full"][-1]["next_date"] == "2024-01-03"
    assert pd.isna(frame.target_up_next.iloc[-1])


def test_validate_rejects_changed_selection_or_snapshot(tmp_path):
    from factor_study import read_lock
    from study_data import write_json

    scores = {name: summary(.252) for name in trial_names()}
    scores["price"] = summary(.249)
    lock = {"candidate": "price", "manifest_sha256": "original", "metrics": scores}
    file = tmp_path / "selection.json"
    write_json(file, lock)
    assert read_lock(file, "original") == lock
    with pytest.raises(ValueError):
        read_lock(file, "new-data")
    write_json(file, {**lock, "candidate": "volume"})
    with pytest.raises(ValueError):
        read_lock(file, "original")


def test_block_intervals_are_paired_by_day_and_deterministic():
    from factor_study import paired_intervals

    def build(score):
        return {str(s): [signal(f"2024-03-{i:02}", f"2024-03-{i+1:02}", 1, score)
                         for i in range(1, 21)] for s in range(4)}
    report = paired_intervals(build(.7), build(.6))
    assert report["brier_delta"] == pytest.approx([-.07, -.07])
    assert report["lift_delta"] == pytest.approx([0, 0])
    assert report == paired_intervals(build(.7), build(.6))
