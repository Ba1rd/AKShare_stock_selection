import numpy as np
import pytest

from research.rotation.execution import Tape, TargetPlan


def toy():
    p = np.full((4, 6), 1000)
    prices = p.copy()
    prices[1, :3] += 80
    prices[1, 3:] -= 80
    m = np.ones_like(p, dtype=bool)
    names = tuple(f"{i:06d}" for i in range(6))
    return Tape(("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"),
                names, p, prices, np.vstack((p[0], prices[:-1])), m, ~m, ~m)


def test_independent_cash_and_joint_marking_are_not_average_drawdowns():
    from research.rotation.portfolio import combine, ledger
    tape = toy()
    a, b = (ledger(tape, {0: TargetPlan(names, 2, .9, (1e6,)*3)}, (0, 3), 500000)
            for names in (tape.symbols[:3], tape.symbols[3:]))
    result = combine(a, b)
    assert len(result.trades) == 6
    assert a.daily[0]["cash"] == b.daily[0]["cash"]
    assert result.daily[0]["nav"] == pytest.approx(a.daily[0]["nav"] + b.daily[0]["nav"])
    assert result.stats["max_drawdown"] < .005 < min(a.stats["max_drawdown"], b.stats["max_drawdown"])
    assert result.stats["fees"] == pytest.approx(a.stats["fees"]+b.stats["fees"])
    assert result.daily[0]["exposure"] == pytest.approx(
        result.daily[0]["core"]+result.daily[0]["satellite"])
    b.daily[0]["date"] = "2024-01-01"
    with pytest.raises(ValueError):
        combine(a, b)


def test_same_name_has_independent_budgets_and_two_sets_of_minimum_fees():
    from research.rotation.portfolio import combine, ledger
    tape = toy()
    names = tape.symbols[:3]
    p = {0: TargetPlan(names, 20, .9, (1e6,)*3)}
    a, b = (ledger(tape, p, (0, 3), cap) for cap in (800000, 200000))
    run = combine(a, b)
    assert a.events[0]["shares"] > b.events[0]["shares"]
    assert run.stats["open_count"] == 6
    assert len(run.events) == 6 and {e["sleeve"] for e in run.events} == {"core", "satellite"}


def test_pass_requires_both_periods_and_both_risk_and_return():
    from research.rotation.portfolio import passes
    def stage(r, d):
        return {"accounts": [dict(id="fixed", net_return=.1, max_drawdown=.09),
                             dict(id="new", net_return=r, max_drawdown=d)]}
    win = stage(.11, .09)
    assert passes("new", win, win)
    assert not passes("new", stage(.11, .091), win)
    assert not passes("new", win, stage(.1, .08))


def test_fixed_benchmark_keeps_original_policy_and_satellite_budget_is_separate():
    from research.rotation.portfolio import orders
    names = tuple(f"{i:06d}" for i in range(30))
    x = {"adv": np.full((1, 30), 10000000.)}
    ranks = {"stable": (np.arange(30), np.arange(30)),
             "dip": (np.arange(30)[::-1], np.arange(30))}
    state = {"target": .35, "pressure": False}
    fixed = orders("fixed", names, x, 0, ranks, state, 1)
    sat = orders("dip", names, x, 0, ranks, state, 1)
    assert fixed.names == names[3:6] and fixed.risk == .75
    assert sat.risk == .35 and sat.trim
    assert set(fixed.names).isdisjoint(sat.names)


def test_sector_rank_is_same_day_and_excludes_unknown_or_small_groups():
    from research.rotation.portfolio import industry_scores
    groups = np.array(["银行"]*6 + ["科技"]*6 + [""]*3 + ["极小"]*4)
    x = dict(eligible=np.ones((2, 19), bool), r5=np.zeros((2, 19)), r20=np.zeros((2, 19)))
    x["eligible"][0, 0] = False
    x["r5"][0, :6] = .05
    x["r5"][0, 0] = -1
    heat, table = industry_scores(groups, x, 0)
    assert [r["name"] for r in table] == ["银行", "科技"]
    assert table[0]["r5"] == pytest.approx(.05) and table[0]["count"] == 5
    assert heat[1] > heat[7] and np.isnan(heat[12:]).all()
    x["r5"][1] += .9
    assert industry_scores(groups, x, 0)[1] == table


def test_sector_changes_selection_and_missing_industry_cannot_improve_it():
    from research.rotation.portfolio import satellite_ranks
    names = tuple(f"{i:06d}" for i in range(18))
    heat = np.array([35.]*6+[90.]*6+[np.nan]*6)
    ranks = {k: (np.arange(18), np.full(18, 50.)) for k in ("stable", "dip", "trend")}
    r = satellite_ranks(names, ranks, heat)
    assert list(r["sector"][0][:6]) == list(range(6, 12))
    assert len(r["sector"][0]) == 12
    assert r["sector"][1][0] == pytest.approx(60.)
    heat[:] = np.nan
    with pytest.raises(ValueError):
        satellite_ranks(names, ranks, heat)


def test_lock_does_not_use_future_or_models_without_industries():
    from research.rotation.portfolio import lock
    def row(key, stress, drawdown):
        return dict(id=key, avg_exposure=.70, max_drawdown=drawdown, stress=stress)
    report = dict(first="2024-01-02", last="2025-12-31", accounts=[
        row("fixed", .34, .07), row("invest", .9, .07),
        row("sector", .35, .06), row("sector_dip", .5, .081)])
    assert lock(report) == ("sector", True)
    with pytest.raises(ValueError):
        lock(dict(report, last="2026-12-28"))


def test_long_core_and_industry_caps_use_only_declared_signals():
    from research.rotation.portfolio import orders, diversified
    symbols = tuple(f"{i:06d}" for i in range(18))
    ranks = {"stable": (np.arange(18), np.arange(18)[::-1])}
    x = {"adv": np.full((1, 18), 2e7)}
    state = {"pressure": False, "target": .95}
    p = orders("patient", symbols, x, 0, ranks, state, 0)
    assert p.h == 60 and p.risk == .85
    risk = orders("guard", symbols, x, 0, ranks, dict(state, pressure=True), 0)
    assert risk.risk <= .55 and risk.trim
    groups = np.array(["A"] * 6 + list("BCDEFGHIJKLM"))
    idx, scores = diversified(ranks["stable"], groups)
    assert list(idx[:4]) == [0, 1, 6, 7]
    assert len(idx) == 12 and scores[2] == ranks["stable"][1][6]


def test_holding_period_and_light_industry_weight_are_chosen_on_signal_day():
    from research.rotation.portfolio import orders, satellite_ranks
    names = tuple(f"{i:06d}" for i in range(18))
    ranks = {key: (np.arange(18), np.full(18, 60.)) for key in ("stable", "dip", "trend")}
    x = {"adv": np.full((1, 18), 2e7)}
    heat = np.full(18, 80.)
    ranks.update(satellite_ranks(names, ranks, heat))
    assert ranks["light"][1][0] == pytest.approx(62.)
    for b, h in [(65, 20), (50, 20), (30, 60)]:
        state = {"pressure": False, "bull": b, "target": .54}
        assert orders("cycle", names, x, 0, ranks, state, 0).h == h
    pressure = {"pressure": True, "bull": 40, "target": .10}
    assert orders("cycle", names, x, 0, ranks, pressure, 0).risk == .5


def test_satellite_disjoint_from_core_candidates_and_weights_are_explicit():
    from research.rotation.portfolio import MODELS, satellite_ranks
    names = tuple(f"{i:06d}" for i in range(36))
    heat = np.linspace(80., 20., 36)
    ranks = {k: (np.arange(36), np.arange(100,64,-1)) for k in ("stable","dip","trend")}
    assert set(satellite_ranks(names, ranks, heat)["separate"][0][:12]).isdisjoint(range(12))
    assert {spec.weight for spec in MODELS.values()} >= {70,80,90}


def test_challenge_fails_closed_if_archive_already_exists(tmp_path):
    from research.rotation.portfolio_run import run
    with pytest.raises(FileExistsError):
        run(tmp_path, tmp_path)


def test_new_core_caps_respond_to_market_and_never_scale_up_on_pressure():
    from research.rotation.portfolio import orders
    names = toy().symbols
    x = {"adv": np.full((1, 6), 2e7)}
    ranks = {"stable": (np.arange(6), np.arange(6))}
    def risk(key, bull, pressure=False):
        return orders(key, names, x, 0, ranks, dict(bull=bull, pressure=pressure), 0).risk
    assert [risk("cautious", b) for b in (15, 50, 75)] == [.65, .75, .85]
    assert risk("cautious", 80, True) == risk("steady", 80, True) == .50
    assert risk("steady", 80) == .75


def test_matched_control_and_joint_curve_keep_real_initial_cash():
    from research.rotation.portfolio_run import curve
    from research.rotation.portfolio import MODELS, combine, ledger
    import pandas as pd
    a, b = (MODELS[k] for k in ("sector_cautious", "cautious_only"))
    assert a.core == b.core and a.weight == b.weight and b.satellite == "stable"
    tape = toy()
    plan = {0: TargetPlan(tape.symbols[:3], 2, .9, (1e6,)*3)}
    c, s, ref = (ledger(tape, plan, (0,3), v) for v in (800000,200000,1000000))
    market = pd.DataFrame(dict(index_close=[100., 104., 105., 98.]))
    graph = curve(tape, market, 0, combine(c, s), ref)
    assert graph[0]["nav"] == graph[0]["fixed"] == graph[0]["benchmark"] == 1
    assert graph[1]["core"] > graph[1]["satellite"]
    assert graph[-1]["date"] == tape.dates[-1] and graph[-1]["benchmark"] == .98


def test_published_portfolio_matches_selection_industry_curve_and_benchmark():
    import json
    from research.rotation.portfolio import lock, passes
    from research.rotation.industry_history import HISTORY
    from study_data import DOCS, fingerprint
    page = DOCS / "v8-dashboard.json"
    choice = DOCS / "v8-selection.json"
    data = json.loads(page.read_bytes())
    selection = json.loads(choice.read_bytes())
    checks = json.loads((DOCS / "v8-checks.json").read_bytes())
    assert checks["snapshot"] == fingerprint(page)
    assert checks["selection"] == fingerprint(choice)
    assert selection["history"] == fingerprint(HISTORY)
    assert data["stages"]["selection"] == selection["selection"]
    assert lock(selection["selection"]) == (data["choice"], True)
    stages = data["stages"]
    assert data["qualified"] == passes(data["choice"], stages["validation"], stages["continuous"])
    assert len(data["curve"]) == 725 and len(checks["rotation"]) == 24
    assert sum(s["nav"] for s in data["sleeves"]) == pytest.approx(data["curve"][-1]["nav"]*1000000)
    for a in stages["continuous"]["accounts"]:
        if a["id"] in ("fixed", data["choice"]):
            field = "fixed" if a["id"] == "fixed" else "nav"
            assert a["net_return"] == pytest.approx(data["curve"][-1][field] - 1)
