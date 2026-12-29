"""V9 股票资金池。信号日收盘后确定退出批次和次日开盘买单。"""
from collections import Counter
from dataclasses import dataclass
from math import floor

import numpy as np

from research.broker import Run, metrics
from research.rotation.execution import Ticket, _mark, simulate
from research.rotation.evidence import audit, cents


@dataclass(frozen=True)
class Policy:
    label: str
    round: int
    exit: str = ""
    horizon: int = 20
    exposure: float = .75
    cap: float = .15
    style: str = ""
    etf: int = 0
    refill: bool = False
    pullback: bool = False
    omit: str = ""


@dataclass(frozen=True)
class Decision:
    targets: dict
    names: dict
    horizons: dict
    adv: np.ndarray
    relative: np.ndarray
    rank: np.ndarray
    heat: np.ndarray


def trigger(policy, day, lot, i):
    j = lot.j
    age = i - lot.i
    if lot.sleeve == "short" or age < 5:
        return None
    if policy.exit == "weak" and day.rank[j] > 120 and day.relative[j] < -.04:
        return "weak"
    if policy.exit == "decay" and day.heat[j] < 30 and day.relative[j] < -.02:
        return "decay"
    if policy.exit == "review" and age >= 20 and day.rank[j] > 60:
        return "review"
    return None


def allocate(policy, day, tape, lots, i, nav, cash):
    """各仓共用现金，禁止同日重复申报。卖单按昨收规划，卖款最早下一日再用。"""
    reductions, held, used, remaining = {}, Counter(), Counter(), []
    blocked = set()
    for lot in lots:
        key, j = lot.sleeve, lot.j
        value = _mark(lot, tape, i)
        held[key] += value
        used[j] += value
        if i + 1 >= lot.i + lot.h:
            continue
        reason = trigger(policy, day, lot, i)
        if reason:
            reductions[lot.i, j] = reason
            blocked.add(j)
        else:
            remaining.append((lot, value))
    for key, target in day.targets.items():
        keep = [(lot, v) for lot, v in remaining if lot.sleeve == key]
        surplus = sum(v for _, v in keep) - nav * target
        if surplus > (0 if not target else nav * (.10 if key == "core" else .04)):
            for lot, value in sorted(keep, key=lambda pair: -day.rank[pair[0].j]):
                reductions[lot.i, lot.j] = "resize"
                blocked.add(lot.j)
                surplus -= value
                if surplus <= 0:
                    break
    available = min(cash, .24 * nav, max(0, nav * sum(day.targets.values()) - (nav - cash)))
    orders = []
    for key, target in day.targets.items():
        gap = min(available, target * nav - held[key])
        if gap <= 0:
            continue
        candidates = [(slot, j) for slot, j in enumerate(day.names[key], 1) if j not in blocked]
        if policy.refill:
            candidates = [(slot, j) for slot, j in candidates if policy.cap * nav - used[j] > .005 * nav][:3]
        for slot, j in candidates:
            budget = floor(min(available, gap / len(candidates), .5 * float(day.adv[j]),
                               policy.cap * nav - used[j]) + 1e-7)
            if budget > 0:
                orders.append(Ticket(j, slot, budget, day.horizons[key], key))
                available -= budget
                blocked.add(j)
    return reductions, orders


def stocks(tape, plans, span, policy, capital, costs):
    def instructions(lots, i, nav, cash):
        return allocate(policy, plans[i], tape, lots, i, nav, cash)
    run = simulate(tape, {}, first=span[0], last=span[1], capital=capital, costs=costs, allocator=instructions)
    for i, row in enumerate(run.daily, span[0]):
        row['multiplier'] = sum(plans[i].targets.values())
    audit(run)
    return run


def targets(policy, state):
    if not policy.style:
        return {"core": policy.exposure}
    # 短线资金只在接力条件成立时启用。核心与卫星共用资金，不跨日透支。
    if policy.style == "constant":
        return {"core": .75, "trend": .05, "short": .01}
    if policy.style == "anchor":
        if state["pressure"]:
            return {"core": .65, "trend": 0., "short": 0.}
        hot = state["style"] == "短线"
        trend = .02 if state["style"] == "防守" else .04 if hot else .10 if state["bull"] >= 65 else .06
        return {"core": policy.exposure, "trend": 0. if policy.omit == "trend" else trend,
                "short": .06 if hot and policy.omit != "short" else 0.}
    scale = {"balanced": 1., "light": .5, "active": 1.5}[policy.style]
    if state["pressure"]:
        total, trend, short = .55, 0., 0.
    elif state["style"] == "防守":
        total, trend, short = .70, .04, 0.
    elif state["style"] == "短线":
        total, trend, short = .82, .06, .10
    elif state["bull"] >= 65:
        total, trend, short = .82, .16, 0.
    else:
        total, trend, short = .75, .10, 0.
    return {"core": round(total - scale * (trend + short), 4),
            "trend": round(trend * scale, 4), "short": round(short * scale, 4)}


def consolidate(stock, fund):
    """独立的长期 ETF 底仓。按分核对总净值，分红应收不计入现金和持仓市值。"""
    initial = cents(stock.stats["initial"]) + cents(fund.stats["initial"])
    peak = previous = initial
    daily = []
    for a, b in zip(stock.daily, fund.daily, strict=True):
        if a["date"] != b["date"]:
            raise ValueError("ETF 交易日未对齐")
        cash = cents(a["cash"]) + cents(b["cash"])
        marked = cents(a["marked"]) + cents(b["marked"])
        nav = cash + marked + cents(b["receivable"])
        if nav != cents(a["nav"]) + cents(b["nav"]):
            raise ValueError("组合日终资产不平")
        peak = max(peak, nav)
        weights = {k: a.get(k, 0.) * cents(a["nav"]) / nav for k in ("core", "trend", "short")}
        daily.append(dict(date=a["date"], signal=a["signal"], nav=nav/100, marked=marked/100,
                          receivable=b["receivable"], cash=cash/100, drawdown=1-nav/peak,
                          daily_return=nav/previous-1, exposure=marked/nav,
                          adjustments=a["adjustments"]+b["adjustments"], etf=cents(b["marked"])/nav, **weights))
        previous = nav
    events = sorted(stock.events + fund.events, key=lambda e: e["date"])
    stats = metrics(daily, stock.trades, events, initial/100,
                    stock.stats["open_count"] + fund.stats["open_count"])
    return Run(daily, stock.trades, events, stats)
