"""大盘量能特征消融。两种探针共用同一信号日和模型超参数。"""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from research.rotation.execution import DayPlan
from research.rotation.features import FACTORS, ENVIRONMENT
from research.rotation.training import model_matrix, signature, align_training, NET
from research.rotation.experiment import add_controls


def test_remove_only_aggregate_turnover():
    x = {k: np.ones((3, 4)) * (i + 1) for i, k in enumerate(FACTORS)}
    m = pd.DataFrame({k: np.arange(1, 4) + i for i, k in enumerate(ENVIRONMENT)})
    normal = model_matrix(x, m)
    test = model_matrix(x, m, blind=True)
    names = FACTORS + ENVIRONMENT
    modified = [names[i] for i in range(len(names)) if not np.array_equal(normal[:, :, i], test[:, :, i])]
    assert modified == ["amount_ratio", "amount_5_60"]
    np.testing.assert_array_equal(test[:, :, [names.index(i) for i in modified]], 0)
    m.amount_ratio = 100000
    m.amount_5_60 = -3
    np.testing.assert_array_equal(test, model_matrix(x, m, blind=True))
    assert signature("same") != signature("same", blind=True)


def test_no_volume_controls_copy_other_constraints_and_use_separate_scores():
    tape = SimpleNamespace(symbols=("600001", "600002", "600003", "600004"))
    plan = DayPlan(tape.symbols[:3], 3, 0.51, (30.0, 40.0, 50.0))
    plans = {"quant_xgb": {0: plan}, "no_volume": {0: DayPlan(tape.symbols[1:], 3, 0.60)}}
    x = {"board_tier": np.zeros((1, 4)), "adv": np.array([[6000, 8000, 10000, 12000]])}
    pred = {"blind3": np.array([[1.0, 4.0, 3.0, 2.0]])}
    add_controls(tape, x, plans, pred)
    assert plans["quant_xgb"][0] is plan
    assert plans["fixed_xgb"][0] == DayPlan(plan.names, 3, 0.60, plan.liquidity)
    assert plans["blind_xgb"][0] == DayPlan(tape.symbols[1:], 3, 0.60, (40.0, 50.0, 60.0))
    plans["no_volume"][0] = DayPlan(tape.symbols[1:], 2, 0.60)
    with pytest.raises(ValueError):
        add_controls(tape, x, plans, pred)


def test_maturity_and_samples_must_match():
    def monthly():
        return dict(
            first="2026-04-01",
            last="2026-04-30",
            models={k: dict(rows=300, days=50, exit_max="2026-03-31") for k in NET},
        )

    a = monthly()
    b = monthly()
    del b["models"]["all2"]
    align_training([a], [b])
    b["models"]["net3"]["rows"] -= 1
    with pytest.raises(ValueError):
        align_training([a], [b])
    with pytest.raises(ValueError):
        align_training([a], [])
