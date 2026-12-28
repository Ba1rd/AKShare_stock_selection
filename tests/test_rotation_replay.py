"""独立逐笔复算，使用老佣金函数及按日遍历，不读标签的成交选择。"""
import numpy as np
import pytest
from research.rotation.execution import Tape, labels
from research.rotation.replay import one, check_targets


def fixture():
    days = (
        "2023-08-21",
        "2023-08-22",
        "2023-08-23",
        "2023-08-24",
        "2023-08-25",
        "2023-08-28",
        "2023-08-29",
    )
    symbols = ("600100", "300001", "688123")
    a = np.full((len(days), len(symbols)), 1000, dtype="i4")
    z = np.zeros_like(a, dtype=bool)
    t = Tape(days, symbols, a.copy(), a.copy(), a.copy(), ~z, z.copy(), z.copy())
    t.close[2, 0] = 900
    t.pre[3, 0] = 900
    t.close[3, 0] = 810
    t.trading[4, 0] = False
    t.close[4, 0] = 810
    t.pre[4, 0] = 810
    t.pre[5, 0] = 405
    t.close[5, 0] = 410
    t.open[1, 1] = 1200
    t.dead[4:, 2] = True
    t.trading[4:, 2] = False
    return t


@pytest.mark.parametrize("h", [2, 3])
def test_independent_scalar_replay(h):
    t = fixture()
    y, end = labels(t, h)
    assert one(t, 0, 0, h)[0] == 5
    assert one(t, 0, 1, h)[0] == -1
    assert one(t, 2, 2, h) == (4, -1.0)
    audit = check_targets(t, y, end, h, seed=6, n=800)
    assert audit["checked"] == np.prod(t.close.shape)
    assert audit["settled"] == np.isfinite(y).sum()
    assert audit["delayed"] > 0 and audit["writeoff"] > 0
    y[0, 0] += 1e-5
    with pytest.raises(ValueError, match="600100"):
        check_targets(t, y, end, h, seed=6, n=800)


def test_every_settled_label_must_have_a_later_exit():
    t = fixture()
    y, end = labels(t, 2)
    end[0, 0] = 1
    with pytest.raises(ValueError, match="退出"):
        check_targets(t, y, end, 2, seed=2, n=1)
    end[0, 0] = -1
    with pytest.raises(ValueError, match="退出"):
        check_targets(t, y, end, 2, seed=2, n=1)
