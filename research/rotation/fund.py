"""510300 静态底仓。未复权价格用厘，分红与交易账本用分，输出金额用元。"""

import csv
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from math import isfinite
from pathlib import Path

from research.broker import Fees, Run, metrics
from research.rotation.execution import charge_fen


@dataclass(frozen=True)
class FundBar:
    open: int
    close: int
    dividend: int
    pay_date: str
    upper: int


def _mills(text):
    try:
        value = Decimal(text) * 1000
    except InvalidOperation as exc:
        raise ValueError("ETF 价格或红利无效") from exc
    if not value.is_finite() or value != int(value):
        raise ValueError("ETF 行情须精确到厘")
    return int(value)


def read_fund(path, dates):
    """行情与股票交易日历逐行对齐，缺日、重复、异常报价均停止回测。"""
    dates = tuple(dates)
    calendar = set(dates)
    if len(dates) < 2 or dates != tuple(sorted(calendar)):
        raise ValueError("ETF 交易日须升序、唯一且包含信号日")
    bars, previous = {}, None
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["date", "open", "close", "volume", "dividend", "pay_date"]:
            raise ValueError("ETF 行情字段不符")
        for expected, row in zip(dates, rows, strict=True):
            day, opening, close, volume, dividend, pay = row
            if day != expected or date.fromisoformat(day).isoformat() != day:
                raise ValueError(f"ETF 交易日不符，预期 {expected}，收到 {day}")
            opening, close, dividend = map(_mills, (opening, close, dividend))
            if min(opening, close, int(volume)) <= 0:
                raise ValueError(f"{day} ETF 行情缺失或成交量异常")
            if (dividend < 0 or bool(dividend) != bool(pay)
                    or pay and (date.fromisoformat(pay).isoformat() != pay or pay < day
                                or pay <= dates[-1] and pay not in calendar)):
                raise ValueError(f"{day} ETF 红利或发放日异常")
            # 首行只用于发信号。之后按除息参考价和 0.001 元最小变动单位核验行情。
            upper = 0
            if previous is not None:
                reference = previous - dividend
                low, upper = (reference * 9 + 5) // 10, (reference * 11 + 5) // 10
                if not (low <= opening <= upper and low <= close <= upper):
                    raise ValueError(f"{day} ETF 行情超出涨跌停范围")
            bars[day] = FundBar(opening, close, dividend, pay, upper)
            previous = close
    return bars


def _buy(signal, day, bar, cash, costs):
    # 一手 100 份，厘价乘 10 即每手金额（分）。按涨停价预留，单笔最多 100 万份。
    costs = replace(costs, stamp=0, transfer=0)
    lots = min(10000, cash // (bar.upper * 10))
    while lots:
        reserve = bar.upper * lots * 10
        if reserve + sum(charge_fen(reserve, False, costs, False).values()) <= cash:
            break
        lots -= 1
    if bar.open == bar.upper:
        lots = 0
        reason = "limit_up"
    else:
        reason = "filled" if lots else "lot_size"
    event = dict(sleeve="etf", symbol="510300", code="510300", signal=signal, date=day,
                 side="buy", reason=reason, shares=lots * 100, budget=cash / 100)
    if lots:
        value = bar.open * lots * 10
        fees = charge_fen(value, False, costs, False)
        debit = value + sum(fees.values())
        cash -= debit
        event.update(price=bar.open / 1000, value=value / 100, cash_flow=-debit / 100,
                     **{k: v / 100 for k, v in fees.items()})
    return event, cash


def hold(bars, dates, capital, costs=Fees()):
    """首日发信号，下一交易日只尝试一次开盘买入。现金红利不再投资。"""
    dates = tuple(dates)
    if (len(dates) < 2 or not isfinite(capital) or capital < .01
            or tuple(d for d in bars if dates[0] <= d <= dates[-1]) != dates):
        raise ValueError("ETF 须提供连续的信号日、净值日和有效本金")
    nav = peak = round(capital * 100)
    buy, cash = _buy(dates[0], dates[1], bars[dates[1]], nav, costs)
    shares = buy["shares"]
    events, daily, pending = [buy], [], {}
    base = dict(sleeve="etf", symbol="510300", code="510300", signal=dates[0], shares=shares)
    for signal, day in zip(dates, dates[1:]):
        bar = bars[day]
        accrued = bar.dividend * shares // 10 if day != dates[1] else 0
        if accrued:
            pending[bar.pay_date] = pending.get(bar.pay_date, 0) + accrued
            events.append(dict(base, date=day, side="ex_dividend", reason="accrued",
                               pay_date=bar.pay_date, value=accrued / 100, cash_flow=0.))
        paid = pending.pop(day, 0)
        if paid:
            cash += paid
            events.append(dict(base, date=day, side="dividend", reason="paid",
                               value=paid / 100, cash_flow=paid / 100))
        marked = bar.close * shares // 10
        receivable = sum(pending.values())
        previous = nav
        nav = cash + marked + receivable
        peak = max(peak, nav)
        daily.append(dict(date=day, signal=signal, nav=nav / 100, cash=cash / 100,
                          marked=marked / 100, receivable=receivable / 100, holdings=int(bool(shares)),
                          exposure=marked / nav, daily_return=nav / previous - 1,
                          drawdown=1 - nav / peak, adjustments=int(bool(accrued)),
                          turnover=buy.get("value", 0.) / capital / 2 if day == dates[1] else 0.))
    stats = metrics(daily, [], events, capital, int(bool(shares)))
    return Run(daily, [], events, stats)
