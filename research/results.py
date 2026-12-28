"""仅用选择期定仓位，验证时重算选择期并检查锁定文件。"""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from .broker import Fees, ZERO, money, simulate
from .regime import RULES, risk
from .scoring import MODELS

CUT = "2025-12-31"
CAPITAL = 1_000_000.0
FEES = Fees()
STRESS = Fees(slippage=0.0015)


@dataclass
class Panel:
    days: list
    table: pd.DataFrame
    tape: dict
    state: dict
    benchmark: dict


def period(panel, stage):
    if stage == "continuous":
        return panel
    if stage not in ("selection", "validation"):
        raise ValueError("未知阶段")
    pivot = panel.days.index(CUT)
    days = panel.days[: pivot + 1] if stage == "selection" else panel.days[pivot:]
    valid = set(days)
    return Panel(
        days,
        panel.table[panel.table.date.isin(days)],
        {k: v for k, v in panel.tape.items() if k[0] in valid},
        {d: panel.state[d] for d in days},
        {d: panel.benchmark[d] for d in days},
    )


def eligible(table):
    scores = table[list(MODELS)]
    return (
        table.tradestatus.eq(1)
        & table.isST.eq(0)
        & table.volume.gt(0)
        & (scores.ge(0) & scores.le(1)).all(axis=1)
    )


def ranking(table, days):
    """只按信号日字段排序，下一日停牌、涨停都不会提前改变排名。"""
    if table.duplicated(["date", "symbol"]).any():
        raise ValueError("重复行情")
    valid = table[eligible(table)]
    counts = valid.groupby("date").size().reindex(days, fill_value=0)
    if counts.min() < 3:
        raise ValueError("共同样本不足三只")
    picks = {}
    for name in MODELS:
        ordered = valid.sort_values(["date", name, "symbol"], ascending=[True, False, True])
        top = ordered.groupby("date", sort=False).head(3)
        picks[name] = top.groupby("date").symbol.agg(tuple).to_dict()
    return picks


def lock_key(sample):
    """只绑定阶段中的打分、行情、状态和配置。与其他阶段的行情文件摘要无关。"""
    h = sha256()
    meta = [sample.days, sample.state, sample.benchmark, RULES, vars(FEES), CAPITAL, MODELS]
    h.update(json.dumps(meta, sort_keys=True).encode())
    cols = ["date", "symbol", "tradestatus", "isST", "volume", *MODELS]
    values = sample.table[cols].sort_values(["date", "symbol"])
    h.update(values.to_csv(index=False, lineterminator="\n").encode())
    for key, bar in sorted(sample.tape.items()):
        h.update(repr((key, tuple(vars(bar).values()))).encode())
    return h.hexdigest()


def choose(stats):
    # 按规则声明顺序消除数值相等时的歧义。
    return max(
        [k for k in RULES if k in stats],
        key=lambda k: round(stats[k]["net_return"] - stats[k]["max_drawdown"], 12),
    )


def audit(run):
    flow = {}
    opened = set()
    for row in run.events:
        if row["reason"] != "filled":
            continue
        d = row["date"]
        value = row["value"] * (1 if row["side"] == "sell" else -1)
        fees = sum(row[k] for k in ("commission", "transfer", "stamp", "slippage"))
        if money(value - fees) != row["cash_flow"]:
            raise ValueError("成交成本不平")
        flow[d] = flow.get(d, 0) + row["cash_flow"]
        key = (row["symbol"], row["signal"])
        if row["side"] == "sell":
            if key not in opened:
                raise ValueError("卖出无对应买入")
            opened.remove(key)
        else:
            opened.add(key)
    cash = initial = run.stats["initial"]
    product = 1.0
    peak = initial
    for day in run.daily:
        cash = money(cash + flow.get(day["date"], 0))
        product *= 1 + day["daily_return"]
        peak = max(peak, day["nav"])
        if (
            cash != day["cash"]
            or cash < 0
            or money(cash + day["marked"]) != day["nav"]
            or abs(1 - day["nav"] / peak - day["drawdown"]) > 1e-10
            or abs(initial * product - day["nav"]) > 0.005
        ):
            raise ValueError("日终账不平")
    if (
        len(opened) != run.stats["open_count"]
        or any(t["sell"] <= t["buy"] for t in run.trades)
        or max(d["drawdown"] for d in run.daily) != run.stats["max_drawdown"]
    ):
        raise ValueError("跨日成交或回撤异常")


def simulate_set(sample, stress=False):
    picks = ranking(sample.table, sample.days)
    settings = [(k, k, FEES) for k in RULES]
    if stress:
        settings.extend([("zero", "base", ZERO), ("stress", "base", STRESS)])
    result = {}
    for model in MODELS:
        runs = {}
        for name, rule, fees in settings:
            ratios = {d: risk(s, rule) for d, s in sample.state.items()}
            run = simulate(
                sample.days, picks[model], sample.tape, costs=fees, capital=CAPITAL, multipliers=ratios
            )
            audit(run)
            runs[name] = run
        result[model] = runs
    return result


def selection(panel):
    a = period(panel, "selection")
    runs = simulate_set(a)
    stats = {k: {s: run.stats for s, run in variants.items()} for k, variants in runs.items()}
    return dict(
        first=a.days[1],
        last=a.days[-1],
        days=len(a.days) - 1,
        key=lock_key(a),
        choices={k: choose(v) for k, v in stats.items()},
        stats=stats,
    )


def evaluate(panel, lock):
    if selection(panel) != lock:
        raise ValueError("与选择期锁定记录不符，拒绝复验")
    return {
        s: simulate_set(period(panel, s), stress=True) for s in ("selection", "validation", "continuous")
    }


def paired(left, right, size=20):
    """逐日收益差的循环区块自助法 95% 区间，单位为基点。"""
    if len(left) != len(right) or not len(left):
        raise ValueError("比较须同日期对齐")
    diff = (np.array(left) - np.array(right)) * 1e4
    n = len(diff)
    ci = None
    if n >= size * 3:
        starts = np.random.default_rng(20261228).integers(0, n, (2000, (n + size - 1) // size))
        draw = ((starts[:, :, None] + np.arange(size)) % n).reshape(2000, -1)[:, :n]
        ci = np.quantile(diff[draw].mean(axis=1), [0.025, 0.975]).round(6).tolist()
    return dict(mean_bp=round(float(diff.mean()), 6), interval_bp=ci)


def legs(trades, tape):
    """等权已平仓样本。开盘缺口在买入前已经发生，不计入可得收益。"""
    parts = {k: [] for k in ("missed_gap", "intraday", "rest", "gross", "net")}
    for t in trades:
        first = tape[t["buy"], t["symbol"]]
        exit_value = t["exit"] * t["adjustment"]
        parts["missed_gap"].append(first.open / first.preclose - 1)
        parts["intraday"].append(first.close / first.open - 1)
        parts["rest"].append(exit_value / first.close - 1)
        parts["gross"].append(exit_value / first.open - 1)
        parts["net"].append(t["return"])
    return dict(n=len(trades), **{k: float(np.mean(v)) if v else None for k, v in parts.items()})
