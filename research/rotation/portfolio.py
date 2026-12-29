"""双仓组合。资金独立核账，逐日相加后再算收益、回撤与资金占用。"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from research.broker import Fees, Run, metrics
from research.rotation.adaptive import allocate
from research.rotation.evidence import audit, cents
from research.rotation.execution import TargetPlan, simulate


@dataclass(frozen=True)
class Mix:
    label: str
    core: str
    satellite: str
    weight: int = 80


MODELS = {
    "split": Mix("分仓低波动", "fixed", "stable"),
    "pull": Mix("低波动与回调", "fixed", "dip"),
    "growth": Mix("低波动与动量", "fixed", "trend"),
    "invest": Mix("提高核心仓利用率", "invest", "dip"),
    "sector": Mix("行业强度与低波动", "fixed", "sector"),
    "sector_dip": Mix("行业强度与回调", "fixed", "sector_dip"),
    "sector_trend": Mix("行业强度与动量", "fixed", "sector_trend"),
    "sector_invest": Mix("高仓位与强行业", "invest", "sector"),
    "sector_long": Mix("长持核心与强行业", "patient", "sector"),
    "sector_guard": Mix("核心减仓与强行业", "guard", "sector"),
    "sector_broad": Mix("分散行业与长持核心", "patient", "broad"),
    "sector_balanced": Mix("分散行业与压力减仓", "guard", "broad"),
    "sector_light": Mix("行业轻权重", "fixed", "light"),
    "sector_cycle": Mix("变持有期与强行业", "cycle", "sector"),
    "sector_cycle_light": Mix("变持有期与轻行业", "cycle", "light"),
    "sector_cycle_broad": Mix("变持有期与行业分散", "cycle", "broad"),
    "cycle_only": Mix("变持有期不加行业", "cycle", "stable"),
    "sector_slim": Mix("轻行业与一成卫星", "cycle", "light", 90),
    "sector_large": Mix("轻行业与三成卫星", "cycle", "light", 70),
    "sector_disjoint": Mix("候选去重与轻行业", "cycle", "separate"),
    "sector_steady": Mix("核心上限 75% 与轻行业", "steady", "light"),
    "sector_cautious": Mix("分档核心与轻行业", "cautious", "light"),
    "cautious_only": Mix("分档核心不加行业", "cautious", "stable"),
}


def orders(key, symbols, x, i, ranks, state, k):
    if key in ("cycle", "cautious", "steady"):
        plan = allocate("fixed", symbols, x, i, ranks, state, k)[0]
        risk = .75 if key == "steady" else .85
        if key == "cautious":
            risk = .65 if state["bull"] < 35 else .75 if state["bull"] < 65 else .85
        return replace(plan, risk=.50 if state["pressure"] else risk, trim=True,
                       h=60 if state["bull"] < 35 else 20)
    if key in ("patient", "guard"):
        plan = allocate("fixed", symbols, x, i, ranks, state, k)[0]
        protect = key == "guard" and state["pressure"]
        return replace(plan, risk=.50 if protect else .85, trim=key == "guard", h=60)
    if key in ("fixed", "invest"):
        plan = allocate("fixed", symbols, x, i, ranks, state, k)[0]
        return plan if key == "fixed" else replace(plan, risk=.90)
    idx = ranks[key][0]
    if len(idx) < 12:
        raise ValueError("卫星候选不足十二只")
    start = 3 * (k % 4)
    chosen = idx[start:start + 3]
    return TargetPlan(tuple(symbols[j] for j in chosen), 20, state["target"],
                      tuple(.005 * float(x["adv"][i, j]) for j in chosen), .24, trim=True)


def ledger(tape, plans, bounds, capital, costs=Fees()):
    first, last = bounds
    run = simulate(tape, plans, first=first, last=last, capital=capital, costs=costs)
    audit(run)
    return run


def combine(core, satellite):
    capital = sum(cents(run.stats["initial"]) for run in (core, satellite))
    previous = peak = capital
    daily = []
    for a, b in zip(core.daily, satellite.daily, strict=True):
        if a["date"] != b["date"]:
            raise ValueError("分仓交易日不同")
        cash = cents(a["cash"]) + cents(b["cash"])
        x, y = cents(a["marked"]), cents(b["marked"])
        nav = cash + x + y
        if nav != cents(a["nav"]) + cents(b["nav"]):
            raise ValueError("分仓资产不平")
        peak = max(peak, nav)
        daily.append(dict(date=a["date"], cash=cash/100, nav=nav/100, marked=(x+y)/100,
                          daily_return=nav/previous - 1, drawdown=1 - nav/peak, exposure=(x+y)/nav,
                          core=x/nav, satellite=y/nav, core_nav=a["nav"], satellite_nav=b["nav"],
                          adjustments=a["adjustments"]+b["adjustments"]))
        previous = nav

    def joined(field):
        return [dict(sleeve=k, **row) for k, run in (("core", core), ("satellite", satellite))
                for row in getattr(run, field)]

    trades, events = joined("trades"), joined("events")
    stats = metrics(daily, trades, events, capital / 100,
                    core.stats["open_count"] + satellite.stats["open_count"])
    return Run(daily, trades, events, stats)


def passes(key, validation, continuous):
    for report in (validation, continuous):
        rows = {a["id"]: a for a in report["accounts"]}
        a, b = rows[key], rows["fixed"]
        if not (a["net_return"] > b["net_return"] and a["max_drawdown"] <= b["max_drawdown"]):
            return False
    return True


def industry_scores(groups, x, i):
    """与 v7 展示口径同权重。只使用当时已知行业且当日合格的股票。"""
    pool = np.flatnonzero(x["eligible"][i] & (groups != ""))
    frame = pd.DataFrame({"name": groups[pool], "r5": x["r5"][i, pool].astype(float),
                          "r20": x["r20"][i, pool].astype(float)})
    frame["up"] = frame.r5 > 1e-12
    industry = frame.groupby("name").agg(r5=("r5", "mean"), r20=("r20", "mean"),
                                         count=("r5", "size"), breadth=("up", "mean"))
    industry = industry.loc[industry["count"] >= 5].copy()
    industry["score"] = (40 * industry.r5.rank(pct=True) + 35 * industry.r20.rank(pct=True)
                         + 25 * industry.breadth)
    values = np.full(len(groups), np.nan)
    values[pool] = frame.name.map(industry.score)
    return values, industry.sort_values("score", ascending=False, kind="stable").reset_index().to_dict("records")


def satellite_ranks(symbols, ranks, heat):
    result = {}
    for key, base in (("sector", "stable"), ("sector_dip", "dip"), ("sector_trend", "trend"),
                      ("light", "stable")):
        idx, score = ranks[base]
        valid = np.isfinite(heat[idx])
        idx = idx[valid]
        if len(idx) < 12:
            raise ValueError("行业可用股票不足，无法形成四批候选")
        beta = .10 if key == "light" else .25
        signal = (1 - beta) * score[valid] + beta * heat[idx]
        order = np.lexsort((np.asarray(symbols)[idx], -signal))
        result[key] = (idx[order], signal[order])
    idx, signal = result["light"]
    keep = ~np.isin(idx, ranks["stable"][0][:12])
    result["separate"] = (idx[keep], signal[keep])
    return result


def lock(report):
    if (report["first"], report["last"]) != ("2024-01-02", "2025-12-31"):
        raise ValueError("仅能查看选择期")
    fixed = next(r for r in report["accounts"] if r["id"] == "fixed")
    pool = [r for r in report["accounts"] if r["id"].startswith("sector")]
    filtered = [r for r in pool if r["avg_exposure"] >= .55
                and r["max_drawdown"] <= fixed["max_drawdown"] + .01]
    choice = max(filtered or pool, key=lambda r: round(r["stress"] - 1.5 * r["max_drawdown"], 10))
    return choice["id"], bool(filtered)


def diversified(rank, groups):
    """候选前十二中每行业最多两个席位。"""
    index, scores = rank
    count, positions = {}, []
    for pos, j in enumerate(index):
        group = groups[j]
        if group and count.get(group, 0) < 2:
            positions.append(pos)
            count[group] = count.get(group, 0) + 1
            if len(positions) == 12:
                return index[positions], scores[positions]
    raise ValueError("行业分布不足")
