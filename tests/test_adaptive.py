import numpy as np
import pytest

from research.rotation.execution import DayPlan, Tape, simulate
from research.rotation.evidence import audit


def test_target_fills_only_uninvested_gap_with_a_daily_cap():
    from research.rotation.execution import TargetPlan

    dates = ("2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28")
    names = ("000001", "000002", "000003")
    p = np.full((4, 3), 1000, dtype="i4")
    m = np.ones_like(p, dtype=bool)
    t = Tape(dates, names, p, p, p, m, ~m, ~m)
    limits = (200000.,) * 3
    plans = {0: TargetPlan(names, 20, .80, limits, .30),
             1: TargetPlan(names, 20, .30, limits, .30),
             2: TargetPlan(names, 20, .05, limits, .30)}
    result = simulate(t, plans)
    audit(result)
    assert [e["shares"] for e in result.events] == [9000] * 3 + [900] * 3
    assert result.daily[1]["exposure"] < .30
    assert result.daily[2]["holdings"] == 6
    plain = simulate(t, {0: DayPlan(names, 20, .8, limits)})
    assert plain.events[0]["shares"] == 1200
    with pytest.raises(ValueError):
        TargetPlan(names, 20, .80, limits, 1.5)


def row(**kwargs):
    from types import SimpleNamespace
    d = dict(index_close=4000, ma120=3700, ma20=4050, ma60=3750, ret60=.10,
             width=.80, etf_total=10, amount_5_60=1.22, pressure=False, sigma=.14,
             height=6, lianban=12, promotion=.35, broken_rate=.10, style_spread=.05)
    return SimpleNamespace(**{**d, **kwargs})


def test_market_blocks_short_on_pressure_or_weak_tape():
    from research.rotation.adaptive import regime

    strong = regime(row())
    weak = regime(row(index_close=3100, ma20=3200, width=.12, ret60=-.10, etf_total=-10))
    stress = regime(row(pressure=True))
    assert 65 <= strong["bull"] <= 100 and strong["short"] >= 70
    assert strong["style"] == "短线" and strong["mode"] == "偏牛"
    assert weak["bull"] < 35 and weak["mode"] == "偏熊"
    assert stress["style"] == weak["style"] == "防守"
    assert 0 <= stress["target"] <= weak["target"] < strong["target"] <= 1
    assert regime(row(lianban=1, promotion=.10))["style"] == "趋势"
    assert regime(row(promotion=np.nan))["style"] != "短线"
    with pytest.raises(ValueError):
        regime(row(width=np.nan))


def test_rank_limits_to_eligible_and_uses_signal_day_only():
    from research.rotation.adaptive import rankings

    symbols = tuple(f"{i:06d}" for i in range(5))
    x = {k: np.ones((2, 5)) for k in ("adv", "vol20", "mom60_5", "r5", "r20",
                                      "strength", "streak", "vol_ratio", "ma60", "downside")}
    x["downside"][0] = [4, 3, 2, 1, 0]
    x["eligible"] = np.array([[True] * 4 + [False]] * 2)
    first = rankings(symbols, x, 0)
    assert list(first["stable"][0]) == [3, 2, 1, 0]
    x["downside"][1] = 0
    assert list(rankings(symbols, x, 0)["stable"][0]) == [3, 2, 1, 0]


def test_selection_checks_deployed_capital_and_risk_before_return():
    from research.rotation.adaptive import choose
    rows = [
        dict(id="control", avg_exposure=.1, max_drawdown=.02, stress=.45),
        dict(id="risk", avg_exposure=.8, max_drawdown=.16, stress=.5),
        dict(id="a", avg_exposure=.35, max_drawdown=.09, stress=.24),
        dict(id="b", avg_exposure=.6, max_drawdown=.07, stress=.23)]
    assert choose(rows) == "b"
    assert choose(rows[:2]) is None


def test_rotation_does_not_force_short_off_signal_and_caps_its_budget():
    from research.rotation.adaptive import allocate
    names = tuple(f"{i:06d}" for i in range(12))
    x = {"adv": np.full((1, 12), 10_000_000)}
    rank = {k: (np.arange(12), np.arange(12)) for k in ("stable", "trend", "dip")}
    rank["short"] = (np.arange(11, -1, -1), np.arange(12))
    signal = dict(style="短线", target=.80, bull=72)
    short, _ = allocate("switch", names, x, 0, rank, signal, 0)
    assert short.names == names[::-1][:3] and short.h == 3
    assert short.daily_cap <= .06
    steady, _ = allocate("switch", names, x, 0, rank, dict(signal, style="趋势"), 1)
    assert steady.h == 20 and steady.names == names[3:6]
    assert steady.risk == short.risk == .8


def test_all_scenarios_are_simulated_and_checked_against_benchmark():
    from research.rotation.adaptive import evaluate_stage
    import pandas as pd
    dates = ("2026-01-05", "2026-01-06", "2026-01-07")
    prices = np.full((3, 3), 1000)
    m = np.ones_like(prices, dtype=bool)
    names = ("000001", "000002", "000003")
    tape = Tape(dates, names, prices, prices, prices, m, ~m, ~m)
    plans = {"base": {0: DayPlan(names, 2)}, "dynamic": {0: DayPlan(names, 2, 0.)}}
    report, runs = evaluate_stage(tape, pd.DataFrame({"index_close": [100., 95., 110.]}), plans, (0, 2))
    assert report["benchmark"]["net_return"] == pytest.approx(.10)
    assert report["first"] == dates[1] and report["last"] == dates[2]
    base, cash = report["accounts"]
    assert base["short_fills"] == 3
    assert base["stress"] < base["net_return"] < 0
    assert cash["net_return"] == 0 and cash["excess"] == pytest.approx(-.10)
    assert len(runs) == 2


def test_core_keeps_a_floor_in_normal_markets_and_obeys_stress():
    from research.rotation.adaptive import target
    weak = dict(target=.18, pressure=False)
    strong = dict(target=.95, pressure=False)
    assert .18 < target("core", weak) < .75 < target("core", strong) < .95
    assert target("core", dict(target=.10, pressure=True)) == .10
    assert target("fixed", weak) == .75
    assert target("dynamic", weak) == .18


def test_band_fixes_small_day_to_day_changes_without_looking_forward():
    from research.rotation.adaptive import target
    assert [target("band", {"bull": b, "pressure": False}) for b in [10, 34, 35, 64, 65, 100]] == [
        .55, .55, .75, .75, .90, .90]
    assert target("band", {"bull": 80, "pressure": True}) == .10


def test_only_selection_window_can_be_locked():
    from research.rotation.adaptive import lock_choice
    rows = [dict(id=k, avg_exposure=.7, max_drawdown=.08, stress=v) for k, v in
            [("base", .5), ("fixed", .7), ("dynamic", .1), ("band", .2)]]
    with pytest.raises(ValueError):
        lock_choice({"first": "2026-01-05", "last": "2026-12-28", "accounts": rows})
    assert lock_choice({"first": "2024-01-02", "last": "2025-12-31", "accounts": rows}) == "band"


def test_curve_uses_close_signal_for_next_target_and_never_rebases_on_first_gain():
    from research.rotation.adaptive_run import account_curve
    import pandas as pd
    dates = ("2024-01-02", "2024-01-03", "2024-01-04")
    index = pd.DataFrame({"index_close": [100., 104., 102.]})
    daily = [dict(date=dates[1], nav=1100000., exposure=.30), dict(date=dates[2], nav=950000., exposure=.20)]
    info = {i: dict(bull=42 + i, short=6 + i) for i in range(3)}
    plans = {i: DayPlan(("000001", "000002", "000003"), 20, i * .1) for i in range(3)}
    c = account_curve(daily, index, dates, info, plans, 0)
    assert c[0]["nav"] == c[0]["benchmark"] == 1
    assert c[1]["benchmark"] == 1.04 and c[1]["nav"] == 1.10
    assert c[1]["target"] == .1 and c[1]["exposure"] == .3
    assert c[2]["date"] == dates[2] and c[2]["bull"] == 44


def test_cannot_overwrite_a_completed_experiment(tmp_path):
    from research.rotation.adaptive_run import run
    with pytest.raises(FileExistsError):
        run(tmp_path, tmp_path, None)


def test_trim_uses_previous_marks_and_respects_tplusone_suspensions_and_limits():
    from research.rotation.execution import TargetPlan
    dates = ("2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28")
    names = ("000001", "000002", "000003")
    p = np.full((4, 3), 1000, dtype="i4")
    prices = p.copy()
    prices[2, 2] = 900
    tradable = np.ones_like(p, dtype=bool)
    tradable[2, 1] = False
    off = np.zeros_like(tradable)
    tape = Tape(dates, names, p, prices, p, tradable, off, off)
    plans = {i: TargetPlan(names, 20, value, (200000.,)*3, .30, trim=True)
             for i, value in enumerate([.80, .0, .0])}
    result = simulate(tape, plans)
    audit(result)
    assert [e["reason"] for e in result.events if e["side"] == "sell"] == [
        "filled", "suspended", "limit_down", "filled", "filled"]
    assert [t["reduce_signal"] for t in result.trades] == [dates[1], dates[2], dates[2]]
    assert [d["holdings"] for d in result.daily] == [3, 2, 0]
    assert result.trades[0]["held"] == 2
    result.trades[0].pop("reduce_signal")
    with pytest.raises(ValueError):
        audit(result)


def test_selling_decision_precedes_close_and_accounts_for_maturity():
    from research.rotation.execution import TargetPlan
    dates = ("2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28")
    names = ("000001", "000002", "000003")
    p = np.full((4, 3), 1000, dtype="i4")
    m = np.ones_like(p, dtype=bool)
    limits = (200000.,)*3
    plans = {0: TargetPlan(names, 2, .80, limits, .30),
             1: TargetPlan(names, 20, .8, limits, .30),
             2: TargetPlan(names, 20, .06, limits, .30, trim=True)}
    for price in [950, 1070]:
        close = p.copy()
        close[3] = price
        result = simulate(Tape(dates, names, p, close, p, m, ~m, ~m), plans)
        audit(result)
        assert [t["symbol"] for t in result.trades if t.get("reduce_signal")] == list(names[:2])
    plans[0] = TargetPlan(names, 3, .8, limits, .30)
    plans[2] = TargetPlan(names, 20, .25, limits, .30, trim=True)
    result = simulate(Tape(dates, names, p, p, p, m, ~m, ~m), plans)
    audit(result)
    assert len(result.trades) == 3 and not any(t.get("reduce_signal") for t in result.trades)


def test_active_reduction_experiments_keep_their_control_targets():
    from research.rotation.adaptive import LABELS, allocate
    names = ("000001", "000002", "000003")
    x = {"adv": np.full((1, 3), 10_000_000)}
    rank = {"stable": (np.arange(3), np.arange(3))}
    signal = dict(style="防守", bull=18, pressure=False, target=.35)
    for k, ref in [("trim", "dynamic"), ("brake", "band")]:
        assert k in LABELS
        a, b = (allocate(name, names, x, 0, rank, signal, 0)[0] for name in (k, ref))
        assert a.risk == b.risk and a.trim and not b.trim
