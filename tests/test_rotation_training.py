from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from research.rotation.ic import combine, choose, daily_matrix
from research.rotation.training import matured, equal_dates, months, run_fit, model_matrix
from research.rotation.policy import ranked, classical, multidimensional, make_plan
from research.rotation.features import FACTORS, ENVIRONMENT


def test_censored_training():
    eligible = np.ones((10, 5), bool)
    exits = np.broadcast_to(np.arange(10)[:, None] + 2, (10, 5)).copy()
    y = np.full((10, 5), -0.005)
    exits[1, 2] = 6
    exits[2, 3] = -1
    y[2, 3] = np.nan
    mask = matured(eligible, y, exits, 1, 6)
    assert not mask[0].any() and not mask[4:].any()
    assert not mask[1, 2] and not mask[2, 3] and mask[3].all()
    assert mask.sum() == 13
    idx = np.nonzero(mask)[0]
    w = equal_dates(idx)
    assert w.mean() == pytest.approx(1)
    assert np.bincount(idx, weights=w)[1:4] == pytest.approx([13 / 3] * 3)
    assert list(months(("2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-02-01"))) == [
        (1, 2),
        (2, 4),
        (4, 5),
    ]


def test_ic_stability_duplicate_and_fallback():
    n = 12
    a = np.arange(n, dtype=float)
    z = np.column_stack((a, -a, np.ones(n), np.roll(a, 4)))
    matrix = daily_matrix(z, a)
    assert matrix[0, -1] == pytest.approx(1) and matrix[1, -1] == pytest.approx(-1)
    assert np.isnan(matrix[2, -1])
    scores = choose(np.tile(matrix[None, :, :], (63, 1, 1)), ("a", "b", "c", "d"))
    assert (
        list(scores["weights"])[0] == "a" and "b" not in scores["weights"] and "c" not in scores["weights"]
    )
    assert sum(abs(q) for q in scores["weights"].values()) == pytest.approx(1.0)
    assert choose(np.tile(matrix[None, :, :], (59, 1, 1)), ("a", "b", "c", "d"))["weights"] == {}
    reverse = np.tile(matrix[None, :, :], (60, 1, 1))
    reverse[:40, 0, -1] = -0.05
    assert "a" not in choose(reverse, ("a", "b", "c", "d"))["weights"]
    active = np.array([[True, False, True]])
    values = {"a": np.array([[1, 100, 3]]), "strength": np.array([[5, 4, 3]])}
    picked = combine(values, 0, 1, active, {"a": 1.0}, "strength")
    assert np.isnan(picked[0, 1]) and picked[0, 0] < picked[0, 2]
    default = combine(values, 0, 1, active, {}, "strength")
    assert default[0, 0] > default[0, 2]


def environment(**changes):
    default = dict(
        state="震荡",
        quant_state="震荡",
        width=0.52,
        active=True,
        relay=True,
        persistent="正常",
        sigma=0.12,
        pressure=False,
        drawdown=0.04,
        etf_vote=1,
        promotion=0.25,
        amount_ratio=1.1,
    )
    return SimpleNamespace(**(default | changes))


def test_switch_matrix():
    assert classical(environment(state="偏牛", persistent="放量"), "standard") == (60, 1)
    assert classical(environment(state="偏牛", persistent="缩量"), "standard") == (20, 0.6)
    assert classical(environment(state="偏熊", amount_ratio=0.8), "standard") == (2, 0)
    assert classical(environment(state="偏熊"), "defensive") == (2, 0)
    assert classical(environment(state="偏熊", persistent="缩量"), "aggressive") == (2, 0.4)
    assert classical(environment(active=False), "defensive") == (20, 0.325)
    assert classical(environment(persistent="放量"), "standard") == (3, 0.65)
    assert multidimensional(environment(quant_state="偏牛", width=0.61)) == (60, 1.0)
    assert multidimensional(environment(quant_state="偏牛", pressure=True, sigma=0.30)) == (20, 0.125)
    assert multidimensional(environment(quant_state="偏熊", relay=False)) == (20, 0.0)
    assert multidimensional(environment(quant_state="偏熊")) == (2, 0.2)
    assert multidimensional(environment(relay=False)) == (20, 0.6)
    for liquidity in ("缩量", "正常", "放量"):
        r = environment(persistent=liquidity)
        assert multidimensional(r)[0] == 3
        assert multidimensional(r, volume=False) == (3, 0.6)
    assert multidimensional(environment(persistent="缩量"))[1] == pytest.approx(0.51)
    with pytest.raises(ValueError):
        multidimensional(environment(quant_state="未知"))


def test_confirmed_trend_and_fallback():
    s = ("600004", "600002", "600003", "600001", "600005")
    tier = np.array([2, 0, 0, 1, 0])
    values = np.array([0.9, 0.2, 0.2, 0.7, np.nan])
    assert ranked(s, tier, values) == (1, 2, 3)
    assert ranked(s, np.zeros_like(tier), values) == (0, 3, 1)
    with pytest.raises(ValueError):
        ranked(s, tier, np.array([np.nan, np.nan, np.nan, 0.2, 0.3]))
    x = {"adv": np.array([[1000.0, 2000.0, 3000.0, 4000.0, 5000.0]])}
    plan = make_plan(s, (1, 2, 3), 0, 3, 0.65, x, True)
    assert plan.names == ("600002", "600003", "600001") and plan.liquidity == (10.0, 15.0, 20.0)


def test_fit_does_not_use_future_labels_or_eligibility():
    rng = np.random.default_rng(23)
    x = {k: rng.standard_normal((90, 35)).astype("f4") for k in FACTORS}
    m = pd.DataFrame({k: rng.standard_normal(90) for k in ENVIRONMENT})
    y = rng.standard_normal((90, 35)) * 0.05
    ready = np.ones_like(y, dtype=bool)
    exits = np.broadcast_to(np.arange(90)[:, None] + 3, y.shape).copy()
    exits[1:50, 1] = 80
    usable = matured(ready, y, exits, 0, 70)
    model_x = model_matrix(x, m)
    predicted, info = run_fit(model_x, y, usable, ready, 70, 79, 1)
    assert info["rows"] == usable.sum()
    assert np.isfinite(predicted).all()
    y[exits >= 70] = 9999
    ready[79:] = False
    other, _ = run_fit(model_x, y, usable, ready, 70, 79, 1)
    np.testing.assert_array_equal(predicted, other)
