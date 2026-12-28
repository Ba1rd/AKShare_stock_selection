import pytest

from research.rotation.diagnostics import apply_gate, duration, concentration
from research.rotation.execution import DayPlan

NAMES = ("600001", "600002", "600003")


def test_prior_month_only_cold_start_recovery_and_unaltered_lots():
    dates = (
        "2025-01-29",
        "2025-01-30",
        "2025-01-31",
        "2025-02-03",
        "2025-02-04",
        "2025-02-05",
        "2025-03-03",
        "2025-03-04",
        "2025-03-05",
    )
    plans = {i: DayPlan(NAMES, 2 if i != 4 else 60, 0.45, (1000, 2000, 1500)) for i in range(len(dates))}
    histories = {
        2: [100, 95, 97, 101, 102, 103, 200, 200, 200],
        60: [100, 110, 120, 80, 80, 90, 90, 90, 90],
    }
    paused, log = apply_gate(dates, plans, histories, lookback=2)
    assert paused[0] == plans[0] and paused[2] == plans[2]
    assert paused[3].risk == 0 and paused[5].risk == 0
    assert paused[3].names == NAMES and paused[3].h == 2 and paused[3].liquidity == plans[3].liquidity
    assert paused[4] == plans[4] and paused[6] == plans[6]
    assert log[3]["last"] == dates[2] and log[3]["change"] == pytest.approx(-0.03)
    assert log[6]["last"] == dates[5]
    histories[2][3:] = [400, 100, 0.05, 14, 300, 0.7]
    check, record = apply_gate(dates, plans, histories, lookback=2)
    assert [check[i] for i in range(6)] == [paused[i] for i in range(6)]
    assert record[:6] == log[:6]
    assert check[6].risk == 0
    with pytest.raises(ValueError):
        apply_gate(dates, plans, {2: histories[2]})


def test_crossed_holding_period_changes_only_calendar():
    plans = {2: DayPlan(NAMES, 2, 0.6, (100, 200, 300))}
    other = duration(plans, 3)
    assert plans[2].h == 2
    assert other[2] == DayPlan(NAMES, 3, 0.6, (100, 200, 300))
    t = concentration([{"pnl": i, "return": i / 100} for i in range(-3, 13)])
    assert t["best_ten"] == sum(range(3, 13))
    assert t["total"] == sum(range(-3, 13))
    assert t["median"] == pytest.approx(0.045)
    assert concentration([])["median"] is None
