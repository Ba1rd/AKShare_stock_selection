"""按交易日序号运行。价格、现金与逐笔费用内部用分，输出金额用人民币元。"""

from collections import Counter
import csv
from dataclasses import dataclass
from functools import cached_property
from math import floor, isfinite

import numpy as np

from research.broker import Fees, Run, metrics, size_order
from research.feeds import exchange_code
from study_data import DOCS

RETIREMENT = DOCS / "v6-retiring.csv"

HORIZONS = (2, 3, 20, 60)
STAMP_CHANGE = "2023-08-28"
REASONS = ("filled", "suspended", "risk_warning", "outside_band", "limit_up", "limit_down", "delisted")


@dataclass
class Tape:
    dates: tuple
    symbols: tuple
    open: np.ndarray
    close: np.ndarray
    pre: np.ndarray
    trading: np.ndarray
    st: np.ndarray
    dead: np.ndarray

    def __post_init__(self):
        if (
            len(self.dates) < 2
            or tuple(sorted(set(self.dates))) != tuple(self.dates)
            or len(set(self.symbols)) != len(self.symbols)
            or any(
                a.shape != (len(self.dates), len(self.symbols))
                for a in (self.open, self.close, self.pre, self.trading, self.st, self.dead)
            )
        ):
            raise ValueError("日期、股票代码或行情维度错误")

    @cached_property
    def retirement(self):
        start = np.zeros_like(self.st)
        active = np.zeros_like(self.st)
        indices = {s: i for i, s in enumerate(self.symbols)}
        dates = np.asarray(self.dates)
        with RETIREMENT.open(encoding="utf8") as f:
            for item in csv.DictReader(f):
                s = item["symbol"]
                if s in indices:
                    start[dates == item["date"], indices[s]] = True
                    active[dates >= item["date"], indices[s]] = True
        return start, active

    @cached_property
    def restricted(self):
        """退出 ST 后即使简称不再含 ST，退市整理期也不能开新仓。"""
        return self.st | self.retirement[1]

    @cached_property
    def conditions(self):
        low, high = caps(self)
        buy = np.zeros(self.pre.shape, dtype="i1")
        sell = buy.copy()
        buy[self.open >= high] = 4
        sell[self.close <= low] = 5
        for status, price in ((buy, self.open), (sell, self.close)):
            status[(price < low) | (price > high)] = 3
        sell[self.retirement[0]] = 0  # 整理期首日无涨跌幅限制，允许原持有人退出。
        buy[self.restricted] = 2
        for status in (buy, sell):
            status[~self.trading] = 1
            status[self.dead] = 6
        return buy, sell, high


def caps(tape):
    """与 v5 的 limits 相同，价格由未复权参考前收四舍五入到分。"""
    wide = np.array([s.startswith(("688", "689", "30")) for s in tape.symbols])
    change = (np.asarray(tape.dates) < "2026-07-06")[:, None]
    pct = np.where(wide, 20, np.where(tape.st & change, 5, 10)).astype("i4")
    p = tape.pre
    low = np.maximum(1, np.minimum(p - 1, (p * (100 - pct) + 50) // 100))
    high = np.maximum(p + 1, (p * (100 + pct) + 50) // 100)
    return low, high


def charge_fen(value, sell, cost, early):
    """统一标量与数组计费。税率调整前卖方印花税为其后的两倍。"""
    scalar = np.isscalar(value)
    if not scalar:
        value = np.asarray(value, dtype="i8")

    def amount(rate, multiple=1):
        units = round(rate * 1000000)
        if abs(rate * 1000000 - units) > 1e-8:
            raise ValueError("研究费率精度为百万分之一")
        return (value * units * multiple + 500000) // 1000000

    commission = (max if scalar else np.maximum)(round(cost.minimum * 100), amount(cost.commission))
    return dict(
        commission=commission,
        transfer=amount(cost.transfer),
        stamp=amount(cost.stamp, 1 + early) if sell else value * 0,
        slippage=amount(cost.slippage),
    )


def allowances(symbols, budget, high, cost):
    """整手或科创板逐股下取整。按涨停价预留，禁止根据开盘价调整股数。"""
    star = np.array([s.startswith(("688", "689")) for s in symbols])
    gem = np.array([s.startswith("30") for s in symbols])
    step = np.where(star, 1, 100)
    high = high.astype("i8")
    shares = np.minimum(np.where(star, 100000, np.where(gem, 300000, 1000000)), budget // high)
    shares -= shares % step
    while True:
        amount = shares * high
        gap = amount + sum(charge_fen(amount, False, cost, False).values()) - budget
        mask = (gap > 0) & (shares > 0)
        if not mask.any():
            break
        # 按最小申报步长扣减，保留可负担的最大股数。
        shares[mask] -= np.broadcast_to(step, shares.shape)[mask]
    return np.where(shares >= np.where(star, 200, 100), shares, 0)


def rounded(values):
    return np.floor(values + 0.50000001).astype("i8")


def labels(tape, h, costs=Fees(), capital=1_000_000.0):
    """返回 (净收益, 实际退出日序号)。未买、未结算分别保持 NaN 和 -1。"""
    if h not in HORIZONS or not isfinite(capital) or capital <= 0:
        raise ValueError("持有期或本金异常")
    buy, sell, high = tape.conditions
    n, m = tape.close.shape
    day = np.arange(n, dtype="i4")[:, None]

    # 预计算向后最近能结算的交易日。若到期前已摘牌，则在摘牌当日核销。
    def following(mask):
        return np.minimum.accumulate(np.where(mask, day, n)[::-1], axis=0)[::-1]

    due = following(sell == 0)
    death = following(tape.dead)
    end = death.copy()
    end[:-h] = np.minimum(death[:-h], due[h:])
    adjustment = np.ones_like(tape.close, dtype=float)
    np.divide(
        tape.close[:-1], tape.pre[1:], out=adjustment[1:], where=(tape.pre[1:] > 0) & (tape.close[:-1] > 0)
    )
    np.cumprod(adjustment, axis=0, out=adjustment)
    target = np.full((n, m), np.nan)
    exits = np.full((n, m), -1, dtype="i4")
    budget = round(capital * 100) // (3 * h)
    early = np.asarray(tape.dates) < STAMP_CHANGE
    for start in range(0, n - 1, 80):
        stop = min(n - 1, start + 80)
        batch = slice(start + 1, stop + 1)
        shares = allowances(tape.symbols, budget, high[batch], costs)
        rows, j = np.nonzero((buy[batch] == 0) & (shares > 0) & (end[start:stop] < n))
        i = start + rows
        k = end[i, j]
        count = shares[rows, j]
        gross = count * tape.open[i + 1, j]
        debit = gross + sum(charge_fen(gross, False, costs, False).values())
        value = rounded(count * tape.close[k, j] * (adjustment[k, j] / adjustment[i + 1, j]))
        credit = value - sum(charge_fen(value, True, costs, early[k]).values())
        target[i, j] = np.where(tape.dead[k, j], 0, credit) / debit - 1
        exits[i, j] = k
    return target, exits


@dataclass(frozen=True)
class DayPlan:
    names: tuple
    h: int
    risk: float = 1.0
    # 可选每笔成交预算上限（元）。启用时还检查已有头寸后的单股上限。
    liquidity: tuple | None = None

    def __post_init__(self):
        if (
            len(self.names) != 3
            or len(set(self.names)) != 3
            or self.h not in HORIZONS
            or not 0 <= self.risk <= 1
            or (
                self.liquidity is not None
                and (len(self.liquidity) != 3 or any(not isfinite(x) or x < 0 for x in self.liquidity))
            )
        ):
            raise ValueError("每个决定须含三个不同标的、有效持有期、仓位和额度")


@dataclass(frozen=True)
class TargetPlan(DayPlan):
    """risk 为组合目标。按昨收估值补缺口，不提前支用当日卖出款。"""

    daily_cap: float = 0.24
    trim: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.liquidity is None or not 0 < self.daily_cap <= 1:
            raise ValueError("目标建仓须提供流动性约束与有效的每日上限")


@dataclass
class Position:
    i: int
    j: int
    h: int
    quantity: int
    debit: int
    factor: float = 1.0
    sleeve: str = ""


@dataclass(frozen=True)
class Ticket:
    j: int
    rank: int
    budget: int  # 分
    h: int
    sleeve: str = ""


def _mark(position, tape, i):
    return int(tape.close[i, position.j]) * position.quantity * position.factor


def _yuan(items):
    return {k: int(v) / 100 for k, v in items.items()}


def reduction_orders(lots, tape, t, plan, nav):
    """只用昨收选出次日收盘减仓批次。先扣自然到期，再按先进先出整批退出。"""
    if not isinstance(plan, TargetPlan) or not plan.trim:
        return set()
    remaining = [lot for lot in lots if t < lot.i + lot.h]
    surplus = sum(_mark(lot, tape, t - 1) for lot in remaining) - nav * plan.risk
    orders = set()
    if surplus > .10 * nav:
        for lot in remaining:
            orders.add((lot.i, lot.j))
            surplus -= _mark(lot, tape, t - 1)
            if surplus <= 0:
                break
    return orders


def simulate(tape, plans, *, first=0, last=None, costs=Fees(), capital=1_000_000.0, allocator=None):
    """first 是首个信号日，last 是最后一个净值日（含）。缺计划时不买入。"""
    last = len(tape.dates) - 1 if last is None else last
    if not (0 <= first < last < len(tape.dates)) or not isfinite(capital) or capital < 0.01:
        raise ValueError("无效回测区间或资金")
    buy, sell, high = tape.conditions
    where = {s: j for j, s in enumerate(tape.symbols)}
    cash = nav = peak = round(capital * 100)
    events, trades, daily, lots = [], [], [], []
    turnover = 0.0
    for t in range(first + 1, last + 1):
        day = tape.dates[t]
        plan = plans.get(t - 1)
        reductions = reduction_orders(lots, tape, t, plan, nav)
        tickets = []
        if allocator is not None:
            if plan is not None:
                raise ValueError("不能同时使用两种计划")
            reductions, tickets = allocator(lots, t - 1, nav, cash)
            if len({order.j for order in tickets}) != len(tickets):
                raise ValueError("同日申报重复")
            if (sum(order.budget for order in tickets) > cash or
                    any(order.budget < 0 or order.h < 2 for order in tickets)):
                raise ValueError("申报超过现金或持有期无效")
        changes = 0
        used = Counter()
        for lot in lots:
            j = lot.j
            used[j] += _mark(lot, tape, t - 1)
            if not tape.dead[t, j] and tape.pre[t, j] != tape.close[t - 1, j]:
                lot.factor *= int(tape.close[t - 1, j]) / int(tape.pre[t, j])
                changes += 1
        traded = 0
        budget_total = 0
        if plan and plan.risk > 0 and cash > 0:
            if isinstance(plan, TargetPlan):
                gap = nav * plan.risk - (nav - cash)
                budget_total = min(cash, nav * plan.daily_cap, max(0, gap))
            else:
                budget_total = min(cash, nav * plan.risk / plan.h)
        if budget_total > 0:
            equal = budget_total / 3
            for slot, s in enumerate(plan.names):
                j = where[s]
                budget = equal
                if plan.liquidity is not None:
                    budget = min(budget, plan.liquidity[slot] * 100, max(0, 0.15 * nav - used[j]))
                budget = floor(budget + 1e-7)
                tickets.append(Ticket(j, slot + 1, budget, plan.h))
        for order in tickets:
            j, budget = order.j, order.budget
            s = tape.symbols[j]
            reason = REASONS[buy[t, j]]
            shares = (
                size_order(s, budget / 100, int(high[t, j]) / 100, costs) if reason == "filled" else 0
            )
            if reason == "filled" and shares == 0:
                reason = "lot_size"
            item = dict(
                side="buy",
                symbol=s,
                code=exchange_code(s, day),
                date=day,
                signal=tape.dates[t - 1],
                reason=reason,
                shares=shares,
                budget=budget / 100,
                h=order.h,
                rank=order.rank,
            )
            if order.sleeve:
                item["sleeve"] = order.sleeve
            events.append(item)
            if not shares:
                continue
            value = int(tape.open[t, j]) * shares
            charges = charge_fen(value, False, costs, False)
            debit = value + sum(charges.values())
            if debit > budget or debit > cash:
                raise ArithmeticError("买单超过可用资金")
            cash -= debit
            traded += value
            item.update(
                price=int(tape.open[t, j]) / 100,
                value=value / 100,
                cash_flow=-debit / 100,
                **_yuan(charges),
            )
            lots.append(Position(t - 1, j, order.h, shares, debit, sleeve=order.sleeve))
        keep = []
        for lot in lots:
            i, j = lot.i, lot.j
            dead = bool(tape.dead[t, j])
            reduce = not dead and (i, j) in reductions
            if not dead and not reduce and t < i + lot.h:
                keep.append(lot)
                continue
            s = tape.symbols[j]
            reason = REASONS[sell[t, j]]
            item = dict(
                side="writeoff" if dead else "sell",
                signal=tape.dates[i],
                date=day,
                symbol=s,
                code=exchange_code(s, day),
                shares=lot.quantity,
                adjustment=lot.factor,
                reason=reason,
                h=lot.h,
            )
            details = {}
            if lot.sleeve:
                rule = "delisted" if dead else reductions.get((i, j), "expiry")
                details = dict(sleeve=lot.sleeve, exit_rule=rule)
                item.update(details)
            if reduce:
                item["reduce_signal"] = tape.dates[t - 1]
            events.append(item)
            if reason != "filled" and not dead:
                keep.append(lot)
                continue
            value = 0 if dead else floor(_mark(lot, tape, t) + 0.50000001)
            charges = {} if dead else charge_fen(value, True, costs, day < STAMP_CHANGE)
            credit = value - sum(charges.values())
            cash += credit
            traded += value
            price = 0 if dead else int(tape.close[t, j]) / 100
            item.update(price=price, value=value / 100, cash_flow=credit / 100, **_yuan(charges))
            trades.append(
                {
                    **details,
                    "symbol": s,
                    "signal": tape.dates[i],
                    **({"reduce_signal": tape.dates[t - 1]} if reduce else {}),
                    "buy": tape.dates[i + 1],
                    "sell": day,
                    "h": lot.h,
                    "held": t - i,
                    "reason": reason,
                    "entry": int(tape.open[i + 1, j]) / 100,
                    "exit": price,
                    "shares": lot.quantity,
                    "adjustment": lot.factor,
                    "debit": lot.debit / 100,
                    "credit": credit / 100,
                    "pnl": (credit - lot.debit) / 100,
                    "return": credit / lot.debit - 1,
                }
            )
        lots = keep
        marked = floor(sum(_mark(l, tape, t) for l in lots) + 0.50000001)
        previous = nav
        nav = cash + marked
        if min(cash, marked) < 0 or nav <= 0:
            raise ArithmeticError("账户现金或估值异常")
        peak = max(peak, nav)
        turnover += traded / previous / 2
        daily.append(
            dict(
                date=day,
                signal=tape.dates[t - 1],
                nav=nav / 100,
                cash=cash / 100,
                marked=marked / 100,
                holdings=len(lots),
                exposure=marked / nav,
                daily_return=nav / previous - 1,
                drawdown=1 - nav / peak,
                multiplier=plan.risk if plan else 0,
                h=plan.h if plan else None,
                adjustments=changes,
                turnover=traded / previous / 2,
            )
        )
        if allocator is not None:
            amounts = Counter()
            for lot in lots:
                amounts[lot.sleeve] += _mark(lot, tape, t)
            daily[-1].update({key: amounts[key] / nav for key in ("core", "trend", "short")})
    stats = metrics(daily, trades, events, capital, len(lots))
    reasons = Counter(e["reason"] for e in events if e["side"] == "buy")
    stats.update(
        turnover=turnover,
        writeoffs=sum(e["side"] == "writeoff" for e in events),
        buy_filled=reasons["filled"],
        attempts=reasons.total(),
        reasons=dict(reasons),
        fill_rate=reasons["filled"] / reasons.total() if reasons else None,
        final_exposure=daily[-1]["exposure"],
    )
    return Run(daily, trades, events, stats)
