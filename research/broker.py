"""两批资金滚动。日期为升序 ISO 交易日，首日只生成信号，所有金额单位为元。"""

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite
from statistics import mean

from research.feeds import exchange_code


@dataclass(frozen=True)
class Bar:
    open: float
    close: float
    preclose: float
    volume: float = 1
    tradestatus: int = 1
    is_st: int = 0


@dataclass(frozen=True)
class Fees:
    commission: float = .00025
    minimum: float = 5.
    transfer: float = .00001
    stamp: float = .0005
    slippage: float = .0005

    def __post_init__(self):
        if any(not isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("交易成本须为非负有限数")


ZERO = Fees(0, 0, 0, 0, 0)
CENT = Decimal(".01")


def money(value):
    return float(Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP))


def charges(value, sell, cost):
    """滑点按成交额另扣，保留撮合参考价，不虚构超过涨跌停的成交价。"""
    def amount(rate):
        return money(Decimal(str(value)) * Decimal(str(rate)))
    return dict(commission=max(cost.minimum, amount(cost.commission)),
                transfer=amount(cost.transfer), stamp=amount(cost.stamp) if sell else 0.,
                slippage=amount(cost.slippage))


def limits(symbol, previous, day, st=False):
    if symbol.startswith(("688", "689", "30")):
        pct = 20
    elif symbol.startswith(("60", "00")):
        pct = 5 if st and day < "2026-07-06" else 10
    else:
        raise ValueError("仅覆盖沪深主板、科创板和创业板")
    p = Decimal(str(previous))
    if not p.is_finite() or p < CENT:
        raise ValueError("无效涨跌停参考价")
    delta = p * pct / 100
    low = min(p - CENT, (p - delta).quantize(CENT, rounding=ROUND_HALF_UP))
    high = max(p + CENT, (p + delta).quantize(CENT, rounding=ROUND_HALF_UP))
    return float(max(CENT, low)), float(high)


def size_order(symbol, budget, cap, costs):
    """在开盘前按最高可能成交价预留资金，避免按未知开盘价倒推股数。"""
    star = symbol.startswith(("688", "689"))
    maximum = 100000 if star else 300000 if symbol.startswith("30") else 1000000
    minimum, step = (200, 1) if star else (100, 100)
    count = min(maximum, int(budget * 100 + 1e-5) // round(cap * 100))
    count -= count % step
    while count >= minimum:
        value = money(count * cap)
        if money(value + sum(charges(value, False, costs).values())) <= budget:
            return count
        count -= step
    return 0


@dataclass
class Lot:
    signal: str
    symbol: str
    buy: str
    shares: int
    cost: float
    entry: float
    last: float
    factor: float = 1.


@dataclass
class Run:
    daily: list
    trades: list
    events: list
    stats: dict


def metrics(daily, trades, events, capital, open_count):
    nav = [capital] + [r["nav"] for r in daily]
    high, worst = capital, 0.
    for value in nav:
        high = max(high, value)
        worst = max(worst, 1 - value / high)
    def total(key):
        return money(sum(r.get(key, 0.) for r in events))
    totals = {k: total(k) for k in ("commission", "stamp", "transfer", "slippage")}
    return dict(days=len(daily), initial=capital, final=nav[-1], net_return=nav[-1]/capital-1,
                max_drawdown=worst, day_win=mean(b > a for a, b in zip(nav, nav[1:])),
                trades=len(trades), trade_win=mean(t["pnl"] > 0 for t in trades) if trades else None,
                mean_trade=mean(t["return"] for t in trades) if trades else None,
                avg_exposure=mean(d["exposure"] for d in daily), open_count=open_count,
                buy_rejected=sum(e["side"] == "buy" and e["reason"] != "filled" for e in events),
                sell_deferred=sum(e["side"] == "sell" and e["reason"] != "filled" for e in events),
                adjustments=sum(d.get("adjustments", 0) for d in daily),
                fees=money(totals["commission"] + totals["transfer"] + totals["stamp"]), **totals)


def _check(s, day, bar, sell):
    if bar.tradestatus == 0 or bar.volume <= 0:
        return "suspended", 0.
    if not sell and bar.is_st:
        return "risk_warning", 0.
    low, high = limits(s, bar.preclose, day, bar.is_st)
    price = bar.close if sell else bar.open
    if not low <= price <= high:
        return "outside_band", high
    if sell and price <= low:
        return "limit_down", high
    if not sell and price >= high:
        return "limit_up", high
    return "filled", high


def simulate(calendar, picks, tape, *, multipliers=None, costs=Fees(), capital=1_000_000.):
    """picks 按信号日索引。先用昨日可用资金买，后卖前日及更早买入的批次。"""
    days = list(calendar)
    if len(days) < 2 or days != sorted(set(days)) or not isfinite(capital) or capital <= 0:
        raise ValueError("交易日须升序、唯一且有信号日，初始资金须为正")
    daily, events, trades, lots = [], [], [], []
    cash = nav = high_water = money(capital)

    def get_bar(day, s):
        if (day, s) not in tape:
            raise ValueError(f"{day} {s} 成交行情缺失")
        return tape[day, s]

    for signal, day in zip(days, days[1:]):
        factor = multipliers[signal] if multipliers is not None and signal in picks else 1.
        names = picks.get(signal, ())
        if (not 0 <= factor <= 1 or len(names) not in (0, 3)
                or len(set(names)) != len(names)):
            raise ValueError("每天须提供三只不同股票，预算系数在 0 和 1 之间")
        budget = min(cash, nav * .5 * factor) / 3
        changes = 0
        for lot in lots:
            b = get_bar(day, lot.symbol)
            if abs(b.preclose - lot.last) > .0001:
                # 仅对隔夜旧仓模拟除权后再投资。同一天新买入的股票没有本次权益。
                lot.factor *= lot.last / b.preclose
                changes += 1
        for s in names if budget > 0 else ():
            b = get_bar(day, s)
            reason, cap = _check(s, day, b, False)
            shares = size_order(s, budget, cap, costs) if reason == "filled" else 0
            if reason == "filled" and shares == 0:
                reason = "lot_size"
            event = dict(signal=signal, date=day, side="buy", symbol=s, code=exchange_code(s, day),
                         shares=shares, reason=reason)
            events.append(event)
            if reason != "filled":
                continue
            value = money(b.open * shares)
            fees = charges(value, False, costs)
            debit = money(value + sum(fees.values()))
            cash = money(cash - debit)
            if cash < 0:
                raise ArithmeticError("买入占用超过可用现金")
            lots.append(Lot(signal, s, day, shares, debit, b.open, b.close))
            event.update(price=b.open, value=value, cash_flow=-debit, **fees)
        keep = []
        for lot in lots:
            s = lot.symbol
            b = get_bar(day, s)
            lot.last = b.close
            if lot.buy == day:
                keep.append(lot)
                continue
            reason, _ = _check(s, day, b, True)
            event = dict(signal=lot.signal, date=day, side="sell", symbol=s,
                         code=exchange_code(s, day), shares=lot.shares, adjustment=lot.factor,
                         reason=reason)
            events.append(event)
            if reason != "filled":
                keep.append(lot)
                continue
            value = money(b.close * lot.shares * lot.factor)
            fees = charges(value, True, costs)
            credit = money(value - sum(fees.values()))
            cash = money(cash + credit)
            event.update(price=b.close, value=value, cash_flow=credit, **fees)
            trades.append({"symbol": s, "signal": lot.signal, "buy": lot.buy, "sell": day,
                           "entry": lot.entry, "exit": b.close, "shares": lot.shares,
                           "adjustment": lot.factor, "debit": lot.cost, "credit": credit,
                           "pnl": money(credit-lot.cost), "return": credit/lot.cost-1})
        lots = keep
        marked = money(sum(l.last * l.shares * l.factor for l in lots))
        prior = nav
        nav = money(marked + cash)
        if min(cash, marked) < 0 or nav <= 0:
            raise ArithmeticError("组合资金或估值异常")
        high_water = max(high_water, nav)
        daily.append(dict(date=day, nav=nav, cash=cash, marked=marked, holdings=len(lots),
                          exposure=marked/nav, daily_return=nav/prior-1,
                          drawdown=1-nav/high_water, multiplier=factor, adjustments=changes))
    return Run(daily, trades, events, metrics(daily, trades, events, capital, len(lots)))
