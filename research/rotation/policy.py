"""收盘信号转换为下一开盘的委托计划。所有选择均固定在开盘之前。"""

import numpy as np

from research.rotation.execution import DayPlan

VARIANTS = ("standard", "defensive", "aggressive")
STATES = ("偏牛", "震荡", "偏熊")


def ranked(symbols, tier, values):
    pool = np.flatnonzero(np.isfinite(values))
    if len(pool) < 3:
        raise ValueError("没有三只可排名的标的")
    order = np.lexsort((np.asarray(symbols)[pool], -values[pool], tier[pool]))
    return tuple(map(int, pool[order[:3]]))


def classical(r, variant):
    if variant not in VARIANTS or r.state not in STATES:
        raise ValueError("大盘规则或状态无效")
    if r.state == "偏牛":
        h, risk = (60 if r.persistent == "放量" else 20), 1.0
    elif r.state == "震荡":
        h = (3 if r.persistent == "放量" else 2) if r.active else 20
        risk = dict(standard=0.65, defensive=0.325, aggressive=0.85)[variant]
    else:
        h = 2
        risk = (
            dict(standard=0.25, defensive=0.0, aggressive=0.40)[variant]
            if r.active and r.amount_ratio >= 0.85
            else 0.0
        )
    if variant != "aggressive" and r.persistent == "缩量":
        risk *= 0.6
    return h, risk


def multidimensional(r, volume=True):
    """量能只可小幅改变风险预算。压力日优先级高于接力和趋势。"""
    if r.quant_state not in STATES or not np.isfinite(r.sigma) or r.sigma < 0:
        raise ValueError("多维风险状态不可用")
    bull = r.quant_state == "偏牛"
    if r.pressure:
        h, risk = 20, 0.25 if bull else 0.0
    elif bull:
        h = 60 if r.width > 0.55 and r.etf_vote == 1 and r.drawdown < 0.06 else 20
        risk = 1.0
    else:
        quiet = r.quant_state == "震荡"
        h = (3 if quiet and r.promotion >= 0.25 else 2) if r.relay else 20
        risk = 0.60 if quiet else (0.20 if r.relay else 0.0)
    risk *= 0.15 / max(0.15, r.sigma)
    if volume:
        risk *= {"缩量": 0.85, "正常": 1.0, "放量": 1.05}[r.persistent]
    return h, float(min(1.0, risk))


def make_plan(symbols, idx, i, h, risk, x, limits=False):
    names = tuple(symbols[j] for j in idx)
    capacity = tuple(float(x["adv"][i, j]) * 0.005 for j in idx) if limits else None
    return DayPlan(names, h, risk, capacity)


def tiers(x, h):
    return x["board_tier" if h <= 3 else "trend_tier"]


def decisions(tape, x, market, pred, i):
    """先公布各策略排名，再应用决策，不读取成交标签。"""
    r = market.iloc[i]
    plans = {}
    for h in (2, 3, 20, 60):
        for stem in ("net", "ic"):
            name = stem + str(h)
            idx = ranked(tape.symbols, tiers(x, h)[i], pred[name][i])
            plans[name] = make_plan(tape.symbols, idx, i, h, 1.0, x)
    idx = ranked(tape.symbols, np.zeros(len(tape.symbols)), pred["all2"][i])
    plans["all2"] = make_plan(tape.symbols, idx, i, 2, 1.0, x)
    for key in VARIANTS:
        h, risk = classical(r, key)
        plans[key] = DayPlan(plans[f"net{h}"].names, h, risk)
    for key in ("quant", "no_volume", "quant_xgb"):
        h, risk = multidimensional(r, volume=key != "no_volume")
        source = ("net" if key == "quant_xgb" else "ic") + str(h)
        where = {s: j for j, s in enumerate(tape.symbols)}
        idx = tuple(where[s] for s in plans[source].names)
        plans[key] = make_plan(tape.symbols, idx, i, h, risk, x, True)
    return plans
