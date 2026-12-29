"""V7. 只从当日截面生成计划。状态、选股、资金分配与历史评估各自独立。"""
from math import isfinite

import numpy as np
import pandas as pd

from research.results import CUT, STRESS
from research.rotation.execution import TargetPlan
from research.rotation.evidence import benchmark, annual
from research.rotation.resilience import run_account


def unit(x):
    return min(max(float(x), 0.), 1.)


def regime(r):
    """0–100 的大盘与短线温度。缺失的接力统计不提供正面证据。"""
    if not all(isfinite(v) for v in (r.index_close, r.ma120, r.ma20, r.ma60, r.width, r.etf_total,
                                      r.ret60, r.amount_5_60, r.sigma, r.height, r.lianban)):
        raise ValueError("市场状态不完整")
    if min(r.ma120, r.ma60, r.index_close, r.ma20) <= 0 or not 0 <= r.width <= 1:
        raise ValueError("均线或市场宽度异常")
    bull = round(20 * unit(.5 + (r.index_close / r.ma120 - 1) / .16)
                 + 15 * unit(.5 + (r.ma20 / r.ma60 - 1) / .10)
                 + 15 * unit(.5 + r.ret60 / .20)
                 + 25 * unit((r.width - .20) / .60)
                 + 25 * unit(.5 + r.etf_total / 16))
    mode = "偏牛" if bull >= 65 else "偏熊" if bull < 35 else "震荡"
    short = round(20 * unit(r.lianban / 8) + 15 * unit((r.height - 1) / 4)
                  + (25 * unit(r.promotion / .30) if isfinite(r.promotion) else 0)
                  + (20 * unit(1 - r.broken_rate / .60) if isfinite(r.broken_rate) else 0)
                  + (10 * unit(.5 + r.style_spread / .08) if isfinite(r.style_spread) else 0)
                  + 10 * unit((r.amount_5_60 - .70) / .60))
    pressure = bool(r.pressure)
    relay = (short >= 70 and r.lianban >= 4 and r.height >= 3 and r.promotion >= .18
             and r.broken_rate <= .35 and r.style_spread >= -.02)
    style = "防守" if pressure or bull < 35 else "短线" if relay else "趋势"
    target = min(.95, .18 + .95 * bull / 100) * .20 / max(.20, r.sigma)
    if pressure:
        target = min(target, .10)
    return dict(bull=bull, short=short, mode=mode, pressure=pressure, style=style,
                target=round(target, 4))


def rankings(symbols, x, i):
    """各分数仅在信号日合格池内计算。首项为按分数排列的全局股票索引。"""
    pool = np.flatnonzero(x["eligible"][i])
    factors = ("downside", "vol20", "adv", "mom60_5", "r5", "r20", "strength", "streak", "vol_ratio")
    frame = pd.DataFrame({k: x[k][i, pool] for k in factors})
    if len(pool) < 3 or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("股票池不足或信号缺失")
    q = frame.rank(pct=True)
    stable = .50 * (1 - q.downside) + .30 * (1 - q.vol20) + .20 * q.adv
    scores = {
        "stable": stable,
        "liquid": .45 * (1 - q.downside) + .20 * (1 - q.vol20) + .35 * q.adv,
        "trend": .72 * stable + .18 * q.mom60_5 + .10 * q.r20,
        "dip": .75 * stable + .15 * q.mom60_5 + .10 * (1 - q.r5),
        "short": .35 * q.strength + .30 * q.vol_ratio + .20 * q.r5 + .15 * q.adv,
    }
    codes = np.asarray(symbols)[pool]
    result = {}
    for name, score in scores.items():
        values = score.to_numpy()
        # 短线先选涨停股，按连板高度、量价强度与代码排序。
        tiers = -frame.streak.to_numpy() if name == "short" else np.zeros(len(values))
        order = np.lexsort((codes, -values, tiers))
        result[name] = (pool[order], values[order] * 100)
    return result


def choose(rows):
    candidates = [r for r in rows if r["avg_exposure"] >= .35 and r["max_drawdown"] <= .12]
    if not candidates:
        return None
    return max(candidates, key=lambda r: round(r["stress"] - r["max_drawdown"], 10))["id"]


LABELS = {
    "base": "上一版低波动排序",
    "fixed": "固定目标 75%",
    "dynamic": "牛熊动态仓位",
    "trend": "动态仓位加动量",
    "dip": "动态仓位加回调",
    "switch": "动量与短线切换",
    "core": "底仓加动态调节",
    "liquid": "底仓加流动性",
    "relay": "底仓与短线切换",
    "band": "牛熊分档仓位",
    "trim": "动态仓位主动减仓",
    "brake": "分档仓位主动减仓",
}


def lock_choice(selection):
    if selection["last"] != CUT or selection["first"] != "2024-01-02":
        raise ValueError("仅允许使用 2024–2025 选择期")
    return choose([r for r in selection["accounts"] if r["id"] not in ("fixed", "base")])


def target(key, signal):
    if key in ("band", "brake"):
        if signal["pressure"]:
            return .10
        return .90 if signal["bull"] >= 65 else .55 if signal["bull"] < 35 else .75
    if key == "fixed":
        return .75
    if key in ("core", "liquid", "relay") and not signal["pressure"]:
        return round(.50 + signal["target"] / 3, 4)
    return signal["target"]


def allocate(key, names, x, i, ranks, signal, k):
    short = key in ("switch", "relay") and signal["style"] == "短线"
    source = "short" if short else "trend" if key in ("trend", "switch") else (
        key if key in ("dip", "liquid") else "stable")
    indices, scores = ranks[source]
    # 趋势前十二名分四批轮转，交易日序号来自冻结日历；短线只取最强三只。
    start = 0 if short else 3 * (k % min(4, len(indices) // 3))
    idx = indices[start:start + 3]
    risk = target(key, signal)
    plan = TargetPlan(tuple(names[j] for j in idx), 3 if short else 20, risk,
                      tuple(.005 * float(x["adv"][i, j]) for j in idx), .06 if short else .24,
                      trim=key in ("trim", "brake"))
    return plan, list(map(float, scores[start:start + 3]))


def evaluate_stage(tape, market, plans, bounds):
    first, last = bounds
    index = benchmark(market, first, last)
    rows, runs = [], {}
    for key, series in plans.items():
        run = runs[key] = run_account(tape, series, bounds)
        stress = run_account(tape, series, bounds, STRESS)
        rows.append(dict(id=key, label=LABELS[key], **run.stats, yearly=annual(run),
                         stress=stress.stats["net_return"], stress_dd=stress.stats["max_drawdown"],
                         excess=run.stats["net_return"] - index["net_return"],
                         short_fills=sum(e["side"] == "buy" and e["reason"] == "filled" and e["h"] <= 3
                                         for e in run.events)))
    return dict(first=tape.dates[first + 1], last=tape.dates[last], benchmark=index, accounts=rows), runs
