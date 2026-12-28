from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from research.broker import ZERO
from research.results import STRESS
from research.rotation.execution import DayPlan, Tape, simulate
from research.rotation.policy import VARIANTS
from research.rotation.experiment import (
    flatten_reference,
    bound,
    selection,
    verify_lock,
    schedule,
    attach_reference,
    score_column,
    stages,
)
from research.rotation.evidence import attribution, audit, ic_report, paired, settlement
from research.scoring import MODELS


def setup():
    dates = (
        "2023-12-29",
        "2024-01-02",
        "2025-12-30",
        "2025-12-31",
        "2026-01-05",
        "2026-01-06",
        "2026-01-07",
    )
    symbols = ("000001", "000002", "000003", "000004")
    arr = np.full((len(dates), 4), 1000, dtype="i4")
    false = np.zeros_like(arr, dtype=bool)
    tape = Tape(dates, symbols, arr.copy(), arr.copy(), arr.copy(), ~false, false.copy(), false.copy())
    market = pd.DataFrame(
        {"state": ["震荡"] * 7, "quant_state": ["偏牛"] * 7, "index_close": np.arange(7) + 100.0}
    )
    plans = {
        k: {i: DayPlan(symbols[:3], 2, r) for i in range(7)} for k, r in zip(VARIANTS, [0.65, 0.325, 0.85])
    }
    return tape, market, plans


def test_no_leaky_lock():
    tape, m, p = setup()
    assert stages(tape) == {"selection": (0, 3), "validation": (3, 6), "continuous": (0, 6)}
    lock = selection(tape, m, p)
    assert lock["choice"] == "defensive"
    assert lock["first"] == "2024-01-02" and lock["last"] == "2025-12-31"
    tape.close[5, 0] = 1060
    p["standard"][3] = DayPlan(tape.symbols[1:], 3)
    assert selection(tape, m, p) == lock
    p["standard"][1] = DayPlan(tape.symbols[1:], 3)
    with pytest.raises(ValueError):
        verify_lock(lock, selection(tape, m, p))
    flat = {k: {"net_return": 0.2, "max_drawdown": 0.1} for k in VARIANTS}
    assert bound(flat) == "standard"


def test_match_v5():
    tape, m, p = setup()
    ref = np.tile(np.array([0.1, 0.3, 0.3, 0.4]), (7, 1))
    raw = flatten_reference(tape, {k: ref.copy() for k in MODELS}, 0, 6)
    assert raw["legacy"][1].names == ("000004", "000002", "000003")
    assert raw["full@35"][4].h == 2
    p["quant"] = {i: DayPlan(tape.symbols[:3], 20, 0.7, (1.0, 2.0, 3.0)) for i in range(7)}
    x = {"adv": np.full((7, 4), 10000.0)}
    attached = attach_reference(tape, x, p, raw, "defensive")
    assert attached["matched"][1].risk == 0.325
    assert attached["matched"][1].names == raw["market@35"][1].names
    assert attached["matched_quant"][4].liquidity == (50.0, 50.0, 50.0)
    assert attached["matched_quant"][4].h == 20


def test_incomplete_reference():
    tape, _, _ = setup()
    day = pd.to_datetime(tape.dates)
    d = pd.DataFrame({"date": day, **{k: 0.55 for k in MODELS}})
    assert score_column(d, day, np.ones(7, bool)).shape == (7, 3)
    with pytest.raises(ValueError):
        score_column(d.iloc[1:], day, np.ones(7, bool))
    d.loc[5, "full@35"] = 1.1
    with pytest.raises(ValueError):
        score_column(d, day, np.ones(7, bool))


def test_costs_reconcile_and_paired():
    tape, m, p = setup()
    plans = p["standard"]
    a, b, c = [simulate(tape, plans, costs=cost) for cost in (ZERO, STRESS)] + [simulate(tape, plans)]
    for r in (a, b, c):
        audit(r)
    assert a.stats["net_return"] == 0 > c.stats["net_return"] > b.stats["net_return"]
    assert c.stats["trade_win"] == 0
    assert settlement(c)["closed_groups"] == 5
    assert paired(a, a, size=3)["ci"] == [0.0, 0.0]
    assert paired(a, b, size=3)["difference"] == pytest.approx(-b.stats["net_return"])
    c.daily[-2]["cash"] += 1
    with pytest.raises(ValueError):
        audit(c)


def test_ic_report_ignores_immature_and_ineligible():
    score = np.tile(np.arange(50, dtype=float), (8, 1))
    mask = np.ones_like(score, bool)
    mask[:, 30:] = False
    exits = np.tile(np.arange(8)[:, None] + 2, (1, 50))
    exits[1, :] = 6
    y = score / 100
    z = ic_report(score, y, exits, mask, 0, 5)
    assert z["days"] == 3 and z["ic"] == pytest.approx(1.0)
    assert z["quintiles"] == pytest.approx([0.025, 0.085, 0.145, 0.205, 0.265])
    y[1, :] = 0
    y[4:, :] = 100
    assert ic_report(score, y, exits, mask, 0, 5) == z


def test_deferred_ledger_and_censored_cohorts():
    tape, m, p = setup()
    tape.trading[2:, 1] = False
    tape.dead[4:, 1] = True
    tape.trading[5:, 0] = False
    run = simulate(tape, p["defensive"])
    audit(run)
    assert run.stats["writeoffs"] == 1
    assert settlement(run)["closed_groups"] < len(set(t["signal"] for t in run.trades))
    rows = attribution(run, dict.fromkeys(tape.dates, "偏牛"))
    assert rows["偏牛"]["trades"] == len(run.trades)
    assert rows["偏牛"]["pnl"] == pytest.approx(sum(t["pnl"] for t in run.trades))


def test_no_partial_group_and_matched_regimes():
    from research.rotation.evidence import cohorts, conditional

    t, m, p = setup()
    t.trading[3:, 1] = False
    plans = p["standard"]
    run = simulate(t, plans)
    g = cohorts(run)
    assert len(g) == 6
    assert g[0]["completed"] and g[0]["sold"] == 3
    assert g[1]["sold"] == 2 and g[1]["bought"] == 3
    assert g[1]["return"] is None and not g[1]["completed"]
    assert g[2]["completed"] and g[2]["bought"] == 2
    assert not g[-1]["completed"] and g[-1]["return"] is None
    m.index = pd.to_datetime(t.dates)
    m["pressure"] = False
    m["relay"] = True
    m["persistent"] = "缩量"
    groups = {f"net{h}": g for h in [2, 3, 20, 60]}
    groups["net60"] = [{**row, "completed": False} if i == 2 else row for i, row in enumerate(g)]
    info = conditional(m, groups, 0, 6)
    row = info["persistent"]["缩量"]
    assert row["signals"] == 6 and row["common"] == 3
    assert row["net2"]["fill"] == pytest.approx(14 / 18)
    assert row["net2"]["win"] == 0 and row["net2"]["held"] == 2.0
    assert row["index20"] is None and row["index_n"] == 0


def test_irregular_live_trade_rejected_even_if_prior_history_ok():
    t, m, p = setup()
    r = simulate(t, p["standard"])
    r.trades[0]["held"] = 1
    with pytest.raises(ValueError):
        audit(r)


def test_calendar_attribution_is_lagged_and_does_not_cross_stage():
    from research.rotation.evidence import conditional

    dates = pd.bdate_range("2022-01-01", periods=60)
    m = pd.DataFrame(
        dict(
            quant_state="偏牛", pressure=False, persistent="正常", relay=False, index_close=np.arange(1.0, 61.0)
        ),
        index=dates,
    )
    sample = [
        dict(signal=d.strftime("%Y-%m-%d"), bought=0, sold=0, attempts=0, completed=False)
        for d in dates[:25]
    ]
    groups = {f"net{h}": sample for h in (2, 3, 20, 60)}
    r = conditional(m, groups, 0, 25)
    assert r["quant_state"]["偏牛"]["index_n"] == 6
    m.loc[dates[26] :, "index_close"] *= 1000
    assert r == conditional(m, groups, 0, 25)


def test_choice_key_binds_retirement_without_reading_later_dates():
    tape, m, p = setup()
    initial = selection(tape, m, p)
    other, _, _ = setup()
    other.retirement[1][5:, 3] = True
    assert selection(other, m, p) == initial
    changed, _, _ = setup()
    changed.retirement[1][1:, 3] = True
    changed.retirement[0][1, 3] = True
    assert selection(changed, m, p)["key"] != initial["key"]
