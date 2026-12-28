import numpy as np
import pandas as pd
import pytest

from research.rotation.context import activity


def mix():
    # 两个状态中缩量天数占比相反，只看全样本会得到错误方向。
    n = 100
    state = np.where(np.arange(n) % 5 < 2, "偏牛", "偏熊")
    low = np.arange(n) % 5 == 0
    low |= (np.arange(n) % 5 == 1) & (np.arange(n) < 50)
    low |= (np.arange(n) % 5 == 2) & (np.arange(n) < 50)
    return pd.DataFrame(
        {
            "quant_state": state,
            "persistent": np.where(low, "缩量", "正常"),
            "height": np.where(low, 4, 2),
            "lianban": np.where(state == "偏牛", 10, 4) + low.astype(int),
            "relay": low,
            "width": np.where(state == "偏牛", 0.8, 0.2),
        },
        index=pd.bdate_range("2025-04-01", periods=n),
    )


def test_market_activity_controls_for_different_regime_mix():
    table = mix()
    r = activity(table)
    assert r["days"] == 100 and len(r["cells"]) == 9
    assert sum(t["n"] for t in r["months"].values()) == 100
    assert r["cells"]["偏熊/缩量"]["n"] == 10
    assert r["cells"]["震荡/正常"] == {"n": 0}
    assert r["cells"]["偏熊/缩量"]["three"] == 1
    assert r["cells"]["偏熊/缩量"]["lianban"] == 5
    effect = r["standardized"]
    assert effect["weights"] == {"偏牛": 0.4, "偏熊": 0.6}
    assert effect["diff"]["lianban"] == pytest.approx(1.0)
    assert effect["diff"]["width"] == pytest.approx(0.0)
    assert effect["diff"]["relay"] == 1.0
    assert (r["overall"]["缩量"]["lianban"] - r["overall"]["非缩量"]["lianban"]) > 3
    for tag in ("20", "60"):
        assert effect[tag]["draws"] == 2000
        if effect[tag]["valid"] >= 1600:
            assert effect[tag]["ci"]["lianban"] == pytest.approx([1, 1])
        else:
            assert effect[tag]["ci"] is None


def test_market_activity_refuses_sparse_strata_and_missing_dates():
    table = mix()
    r = activity(table.iloc[:13])
    assert r["standardized"] is None
    assert r["cells"]["偏牛/放量"]["n"] == 0
    with pytest.raises(ValueError):
        activity(table.iloc[::-1])
    with pytest.raises(ValueError):
        activity(table.assign(quant_state="未知"))
    with pytest.raises(ValueError):
        activity(table.assign(width=np.nan))
