"""以已发布的 v6 验证账户续算紧邻自然日的开盘和盘中快照。到期仓位仍留至收盘。"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
import json
from math import floor
from pathlib import Path

from research.broker import Fees, ZERO, limits, size_order
from research.feeds import AS_OF, exchange_code
from research.rotation.execution import DayPlan, charge_fen
from research.rotation.panel import read_panel
from study_data import DOCS, fingerprint


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def locked_rows(out, hashes, name):
    if fingerprint(out / name) != hashes[name]:
        raise ValueError(f"与发布版指纹不符 {name}")
    return read_rows(out / name)


def fen(value):
    try:
        amount = Decimal(str(value)) * 100
    except InvalidOperation as exc:
        raise ValueError("金额格式错误") from exc
    if not amount.is_finite() or amount != amount.to_integral_value():
        raise ValueError("金额必须精确到分")
    return int(amount)


def next_day(tape):
    day = date.fromisoformat(tape.dates[-1]) + timedelta(days=1)
    if day.weekday() >= 5:
        raise ValueError("仅支持紧邻的自然日为交易日")
    return day.isoformat()


def snapshot(tape, rows, needed):
    """仅用双源一致的开盘及昨收撮合。最新价采用首源，标记各自时间。"""
    day = next_day(tape)
    result, times = {}, []
    for row in rows:
        s = row["symbol"]
        if row["kind"] != "stock" or s not in needed:
            continue
        if s in result or row["code"] != exchange_code(s, day):
            raise ValueError(f"行情重复或挂牌代码错误 {s}")
        for key in ("quote_time", "qq_time"):
            stamp = datetime.strptime(row[key], "%Y-%m-%d %H:%M:%S")
            if stamp.date().isoformat() != day or not (
                time(9, 30) <= stamp.time() <= time(11, 30) or time(13) <= stamp.time() <= time(15)
            ):
                raise ValueError(f"快照日期或时点无效 {s}")
            times.append(stamp)
        prev, opening, last = (fen(row[k]) for k in ("prev", "open", "last"))
        if prev != fen(row["qq_prev"]) or opening != fen(row["qq_open"]):
            raise ValueError(f"双源价格不符 {s}")
        j = tape.symbols.index(s)
        if prev != int(tape.close[-1, j]):
            raise ValueError(f"前收变化需核实除权后再续算 {s}")
        if min(prev, opening, last, int(row["volume"])) <= 0 or row["status"] != "00" or not row["name"].strip():
            raise ValueError(f"无有效成交或状态不明 {s}")
        st = "ST" in row["name"].upper() or "退" in row["name"]
        low, cap = limits(s, prev / 100, day, st)
        if not (fen(low) <= min(opening, last) and max(opening, last) <= fen(cap)):
            raise ValueError(f"价格超出涨跌幅限制 {s}")
        reason = "risk_warning" if st or tape.retirement[1][-1, j] else (
            "limit_up" if opening == fen(cap) else "filled"
        )
        result[s] = dict(symbol=s, code=row["code"], name=row["name"], quote_time=row["quote_time"],
                         qq_time=row["qq_time"], prev=prev / 100, open=opening / 100,
                         last=last / 100, cap=cap, reason=reason)
    if needed - result.keys():
        raise ValueError(f"缺少行情 {sorted(needed - result.keys())}")
    if times and max(times) - min(times) > timedelta(minutes=1):
        raise ValueError("双源快照跨度超过一分钟")
    return result


def restore(events):
    cash = 100_000_000  # 验证期初始资金一百万元，内部按分计算。
    lots = {}
    for e in events:
        cash += fen(e["cash_flow"] or "0")
        key = e["signal"], e["symbol"]
        if e["side"] == "buy" and e["reason"] == "filled":
            if key in lots:
                raise ValueError("重复买入批次")
            lots[key] = e
        elif e["side"] == "writeoff" or (e["side"] == "sell" and e["reason"] == "filled"):
            del lots[key]
    return cash, list(lots.values())


def account(model, tape, book, events, plan, quotes):
    day, signal = next_day(tape), tape.dates[-1]
    cash, lots = restore(events)
    nav, marked = fen(book["nav"]), fen(book["marked"])
    used = Counter()
    old, orders = [], []
    marks = dict(prev=0., open=0., last=0.)
    for e in lots:
        s = e["symbol"]
        i, j = tape.dates.index(e["signal"]), tape.symbols.index(s)
        factor = 1.
        for t in range(i + 2, len(tape.dates)):
            factor *= int(tape.close[t - 1, j]) / int(tape.pre[t, j])
        q = quotes[s]
        shares, h = int(e["shares"]), int(e["h"])
        values = {k: fen(q[k]) * shares * factor for k in marks}
        for k in marks:
            marks[k] += values[k]
        used[s] += values["prev"]
        old.append(dict(model=model, date=day, signal=e["signal"], buy=e["date"], h=h,
                        due=len(tape.dates) >= i + h, shares=shares, adjustment=factor,
                        **{k: v for k, v in q.items() if k != "reason"},
                        prev_value=values["prev"] / 100, open_value=values["open"] / 100,
                        last_value=values["last"] / 100, open_pnl=(values["open"] - values["prev"]) / 100,
                        last_pnl=(values["last"] - values["prev"]) / 100))
    marks = {k: floor(v + 0.50000001) for k, v in marks.items()}
    if (book["date"] != signal or cash != fen(book["cash"]) or nav != cash + marked
            or marked != marks["prev"] or len(lots) != int(book["holdings"])):
        raise ValueError(f"前日持仓或现金无法勾稽 {model}")

    cost = Fees()
    debit = gross = latest = 0
    if plan.risk and cash > 0:
        equal = min(cash, nav * plan.risk / plan.h) / 3
        for slot, s in enumerate(plan.names):
            budget = equal
            if plan.liquidity is not None:
                budget = min(equal, plan.liquidity[slot] * 100, max(0, .15 * nav - used[s]))
            budget = floor(budget + 1e-7)
            q = quotes[s].copy()
            shares = 0
            if q["reason"] == "filled":
                shares = size_order(s, budget / 100, q["cap"], cost)
                if not shares:
                    q["reason"] = "lot_size"
            value, mark = shares * fen(q["open"]), shares * fen(q["last"])
            fees = charge_fen(value, False, cost if shares else ZERO, False)
            paid = value + sum(fees.values())
            if paid > budget or paid + debit > cash:
                raise ArithmeticError("超出预算")
            debit += paid
            gross += value
            latest += mark
            orders.append(dict(model=model, date=day, signal=signal, h=plan.h, rank=slot + 1,
                               **q, budget=budget / 100, shares=shares, value=value / 100,
                               **{k: v / 100 for k, v in fees.items()}, debit=paid / 100,
                               open_pnl=(value - paid) / 100, last_pnl=(mark - paid) / 100))

    opening = cash - debit + marks["open"] + gross
    last = cash - debit + marks["last"] + latest
    summary = dict(
        model=model, signal=signal, date=day, risk=plan.risk, h=plan.h,
        prev_nav=nav / 100, prev_cash=cash / 100, old_lots=len(lots), due=sum(o["due"] for o in old),
        attempts=len(orders), filled=sum(o["shares"] > 0 for o in orders),
        new_value=gross / 100, buy_cost=(debit - gross) / 100, new_debit=debit / 100,
        cash=(cash - debit) / 100, old_open_pnl=(marks["open"] - marked) / 100,
        old_last_pnl=(marks["last"] - marked) / 100, new_open_pnl=(gross - debit) / 100,
        new_last_pnl=(latest - debit) / 100, open_nav=opening / 100, last_nav=last / 100,
        open_return=opening / nav - 1, last_return=last / nav - 1,
    )
    return summary, orders, old


def plans(rows, tape, models):
    groups = defaultdict(list)
    for row in rows:
        if row["signal"] == tape.dates[-1]:
            groups[row["model"]].append(row)
    if set(groups) != set(models):
        raise ValueError("末日账户名单不完整")
    result = {}
    for model, group in groups.items():
        group.sort(key=lambda x: int(x["rank"]))
        if [x["rank"] for x in group] != ["1", "2", "3"] or len({
            (x["h"], x["risk"], bool(x["limit"])) for x in group
        }) != 1:
            raise ValueError(f"末日信号不完整 {model}")
        first = group[0]
        limit = tuple(float(x["limit"]) for x in group) if first["limit"] else None
        result[model] = DayPlan(tuple(x["symbol"] for x in group), int(first["h"]), float(first["risk"]), limit)
    return result


def run(out, quotes, dest):
    if dest.exists():
        raise FileExistsError(f"请指定新的输出目录，避免覆盖研究记录 {dest}")
    published = json.loads((DOCS / "v6-results.json").read_bytes())
    tape, _, _, _, token = read_panel(out)
    if token != published["panel"] or tape.dates[-1] != AS_OF or published["as_of"] != AS_OF:
        raise ValueError("研究面板与已发布版本不符")
    hashes = published["hashes"]
    models = published["stages"]["validation"]["accounts"]
    decisions = plans(locked_rows(out, hashes, "top3.csv"), tape, models)
    needed, histories = set(), {}
    for model, plan in decisions.items():
        prefix = f"validation/{model}-"
        events = locked_rows(out, hashes, prefix + "events.csv")
        book = locked_rows(out, hashes, prefix + "daily.csv")[-1]
        histories[model] = book, events
        needed.update(e["symbol"] for e in restore(events)[1])
        if plan.risk:
            needed.update(plan.names)
    prices = snapshot(tape, read_rows(quotes), needed)
    accounts, orders, holdings = [], [], []
    for model, plan in decisions.items():
        summary, buys, old = account(model, tape, *histories[model], plan, prices)
        accounts.append(summary)
        orders.extend(buys)
        holdings.extend(old)
    export(dest, accounts, orders, holdings)
    print(next_day(tape), len(accounts), "accounts", len(holdings), "old lots", len(orders), "orders",
          sum(a["filled"] for a in accounts), "filled")


def export(dest, accounts, orders, holdings):
    dest.mkdir(parents=True)
    quote = "symbol code name quote_time qq_time prev open last cap"
    order_fields = (f"model date signal h rank {quote} reason budget shares value commission transfer "
                    "stamp slippage debit open_pnl last_pnl")
    lot_fields = (f"model date signal buy h due shares adjustment {quote} "
                  "prev_value open_value last_value open_pnl last_pnl")
    tables = (("accounts", accounts, list(accounts[0])), ("orders", orders, order_fields.split()),
              ("holdings", holdings, lot_fields.split()))
    for name, records, columns in tables:
        with (dest / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    run(**vars(parser.parse_args()))
