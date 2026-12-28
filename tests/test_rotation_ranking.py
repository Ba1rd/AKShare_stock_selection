import numpy as np
import pytest

from research.rotation.ranking import rank_factors, cross_fit, cutoff, shadow, count_ties
from research.rotation.execution import DayPlan


def test_cutoff_exact_ties_respect_priority_and_whole_code():
    symbols = np.array([20, 40, 10, 80, 90, 50])
    values = np.array([6.0, 2.0, 5.0, 2.0, 2.0, np.nan])
    tier = np.array([0, 0, 0, 0, 1, 0])
    result = cutoff(symbols, tier, values)
    assert result["top"] == (0, 2, 1)
    assert result["reverse"] == (0, 2, 3)
    assert result["pool"] == 2 and result["lost"] == 1
    assert not result["flat"]
    values[3] = np.nextafter(2.0, 3.0)
    assert cutoff(symbols, tier, values)["lost"] == 0
    values[:] = 1
    assert cutoff(symbols, tier, values)["flat"]
    with pytest.raises(ValueError):
        cutoff(symbols, tier, np.array([np.nan] * 5 + [0.0]))


def test_scaled_midranks_use_signal_eligibility_only():
    mask = np.array([[True, False, True, True], [False] * 4, [True] * 4])
    raw = {"eligible": mask, "p": np.array([[1, 800, 2, 2], [1, 2, 3, 4], [4, 3, 2, 1.0]])}
    factors = rank_factors(raw, ("p",))
    assert factors.shape == (3, 4, 1)
    np.testing.assert_allclose(factors[0, [0, 2, 3], 0], np.sqrt(12) * np.array([-1.0, 0.5, 0.5]) / 3)
    assert np.isnan(factors[0, 1, 0]) and np.isnan(factors[1]).all()
    raw["p"][2] += 200
    np.testing.assert_equal(factors[0], rank_factors(raw, ("p",))[0])


def test_maturity_daily_weights_and_reused_sufficient_statistics():
    n = 20
    days = 6
    elig = np.ones((days, n), bool)
    elig[0, 10:] = False
    elig[2, 9:] = False
    z = np.tile(np.array([-1.0, 1.0] * 10), (days, 1))
    exits = np.tile(np.arange(days)[:, None] + 2, (1, n))
    # 仅前两日有 10+ 已结算样本，第四日到分割点时仍未结算。
    y = z * np.array([0.2, 0.4, 900, 900, 900, 900])[:, None] + np.arange(days)[:, None]
    cache = {}
    args = (z[:, :, None], elig, y, exits, 0, 5)
    beta, info = cross_fit(*args, cache)
    assert beta[0] == pytest.approx(0.3 / 1.01)
    assert info == dict(rows=30, days=2, last=3)
    y[3:] *= -44
    assert cross_fit(*args, cache)[0] == pytest.approx(beta)
    assert cross_fit(*args, {})[0] == pytest.approx(beta)
    assert cross_fit(*args[:-1], 6, cache)[0] == pytest.approx(cross_fit(*args[:-1], 6, {})[0])
    with pytest.raises(ValueError):
        cross_fit(*args[:-1], 2, {})


def test_shadow_updates_liquidity_without_overwriting_held_plan():
    original = DayPlan(("a", "b", "c"), 20, 0.2, (1, 2, 3))
    s = shadow(original, ("a", "b", "c", "d"), (3, 0, 1), 0, {"adv": np.array([[100, 200, 300, 400]])})
    assert s.names == ("d", "a", "b") and s.liquidity == (2, 0.5, 1)
    assert s.h == 20 and s.risk == 0.2
    assert original.names == ("a", "b", "c")
    assert (
        shadow(DayPlan(original.names, 20, 0.2), ("a", "b", "c", "d"), (3, 0, 1), 0, {}).liquidity is None
    )


def test_count_excludes_last_day_and_reports_watch_days_separately():
    info = [
        dict(lost=n, flat=n > 1, risk=r, ridge_lost=b)
        for n, r, b in [(1, 0, 0), (2, 1, 0), (0, 1, 1), (9, 1, 1)]
    ]
    assert count_ties(info, 0, 3) == dict(days=3, active=2, ties=2, active_ties=1, flat=1, ridge_ties=1)


def test_same_dates_swapped_priorities_no_use_of_future_fills():
    from research.rotation.ranking import alternatives

    original = {3: DayPlan(("10", "20", "30"), 2, 0)}
    symbols = ("30", "20", "40", "10")
    x = {"board_tier": np.zeros((4, 4))}
    p = {"net2": np.array([[1.0, 1.0, 1.0, 1.0]] * 4)}
    z = {"net2": np.array([[0.2, 0.7, 0.9, 0.0]] * 4)}
    orders, rows = alternatives("net2", original, symbols, x, p, z)
    assert orders["reverse"][3].names == ("40", "30", "20")
    assert orders["ridge"][3].names == ("40", "20", "30")
    assert rows[3]["lost"] == 1 and rows[3]["ridge_lost"] == 0
    assert rows[3]["pool"] == 4 and rows[3]["risk"] == 0
    assert orders["ridge"][3].risk == orders["reverse"][3].risk == 0
    with pytest.raises(ValueError):
        alternatives("net2", original, symbols, x, z, p)
