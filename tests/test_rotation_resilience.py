from types import SimpleNamespace

import numpy as np

from research.rotation.execution import DayPlan
from research.rotation import resilience as rs


def test_low_downside_excludes_unavailable_and_does_not_use_future_bars():
    x = {
        "eligible": np.array([[True, True, True, True, False], [True] * 5]),
        "downside": np.array([[4, 3, 2, 1, 0], [1, 2, 3, 4, 5]], float),
        "vol20": np.ones((2, 5)),
        "adv": np.full((2, 5), 10_000_000),
    }
    names = ("000001", "000002", "000003", "000004", "000005")
    picks = rs.rerank(names, x, 0, 20, 0.5, "stable")
    assert picks.names == ("000004", "000003", "000002")
    assert picks.liquidity == (50000., 50000., 50000.)
    assert picks.risk == 0.5 and picks.h == 20
    x["downside"][1] = np.nan
    assert rs.rerank(names, x, 0, 20, 0.5, "stable") == picks


def test_guard_disables_relay_bear_and_pressure_without_raising_other_budgets():
    calm = SimpleNamespace(quant_state="震荡", pressure=False)
    base = DayPlan(("000001", "000002", "000003"), 20, 0.35)
    assert rs.guarded(base, calm) == base
    for row in (SimpleNamespace(quant_state="偏熊", pressure=False),
                SimpleNamespace(quant_state="偏牛", pressure=True)):
        assert rs.guarded(base, row).risk == 0
    for h in (2, 3):
        assert rs.guarded(DayPlan(base.names, h), calm).risk == 0


def test_frozen_candidates_selected_on_net_return_less_drawdown():
    scores = {"stable": {"net_return": .10, "max_drawdown": .04},
              "pullback": {"net_return": .15, "max_drawdown": .14},
              "balanced": {"net_return": -.02, "max_drawdown": .01}}
    assert rs.choose(scores) == "stable"


def test_compare_only_scores_trades_through_stage_end():
    from research.rotation.execution import Tape
    dates = ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
    names = ("000001", "000002", "000003")
    price = np.full((4, 3), 1000, dtype=int)
    mask = np.ones((4, 3), dtype=bool)
    tape = Tape(dates, names, price, price.copy(), price, mask, ~mask, ~mask)
    plans = {0: DayPlan(names, 2), 2: DayPlan(names, 2)}
    result = rs.run_account(tape, plans, (0, 2))
    assert result.stats["trades"] == 3
    assert result.stats["final"] < 1_000_000
    assert len(result.daily) == 2 and result.daily[-1]["date"] == "2024-01-04"
    tape.close[3] = 1100
    assert rs.run_account(tape, plans, (0, 2)).stats == result.stats


def test_restore_xgb_binds_rank_date_and_liquidity(tmp_path):
    import pytest
    from study_data import fingerprint

    path = tmp_path / "top3.csv"
    path.write_text("model,signal,rank,symbol,h,risk,limit\n"
                    "quant_xgb,2026-12-28,1,000003,20,0.5,101\n"
                    "quant_xgb,2026-12-28,2,000002,20,0.5,102\n"
                    "quant_xgb,2026-12-28,3,000001,20,0.5,103\n")
    token = fingerprint(path)
    restored = rs.baseline(path, ("2026-12-25", "2026-12-28"), 1, token)
    assert restored == {1: DayPlan(("000003", "000002", "000001"), 20, 0.5, (101, 102, 103))}
    with pytest.raises(ValueError):
        rs.baseline(path, ("2026-12-25", "2026-12-28"), 0, token)
    path.write_text("changed")
    with pytest.raises(ValueError):
        rs.baseline(path, ("2026-12-25", "2026-12-28"), 1, token)


def test_compare_keeps_original_risk_for_ranking_control():
    import pandas as pd

    names = ("000001", "000002", "000003", "000004")
    x = {k: np.ones((1, 4)) for k in ("vol20", "adv", "r5", "mom60_5")}
    x.update(eligible=np.ones((1, 4), bool), downside=np.array([[4., 3., 2., 1.]]))
    market = pd.DataFrame([dict(quant_state="偏熊", pressure=False)])
    base = {0: DayPlan(names[:3], 2, 0.2)}
    plans = rs.variants(names, x, market, base)
    assert plans["base"][0] == base[0]
    assert plans["guard"][0].risk == 0
    assert plans["stable"][0].risk == 0
    assert plans["stable_rank"][0].risk == 0.2
    assert plans["stable_rank"][0].names == plans["stable"][0].names == names[:0:-1]


def test_research_cannot_overwrite_frozen_selection(tmp_path):
    import pytest

    path = tmp_path / "selection.json"
    path.write_text("original")
    with pytest.raises(FileExistsError):
        rs.evaluate(tmp_path, tmp_path)
    assert path.read_text() == "original"
