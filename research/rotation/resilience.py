"""在 v6 冻结数据上对照选股和风险预算。探索结果不更新线上模型。"""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.broker import Fees
from research.results import STRESS
from research.rotation.evidence import annual, audit, benchmark, paired
from research.rotation.execution import DayPlan, simulate
from research.rotation.experiment import save_rows, stages
from research.rotation.panel import read_panel
from research.rotation.policy import make_plan, ranked
from study_data import DOCS, fingerprint, write_json

# 各列先做当日合格股票中的百分位排名，正权重偏好较高原值。
WEIGHTS = {
    "stable": {"downside": -0.50, "vol20": -0.30, "adv": 0.20},
    "pullback": {"r5": -0.35, "mom60_5": 0.30, "downside": -0.25, "adv": 0.10},
    "balanced": {"downside": -0.35, "vol20": -0.20, "mom60_5": 0.20, "r5": -0.15, "adv": 0.10},
}


def rerank(symbols, x, i, h, risk, style):
    weights = WEIGHTS[style]
    pool = np.flatnonzero(x["eligible"][i])
    frame = pd.DataFrame({k: x[k][i, pool] for k in weights})
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("合格池因子不完整")
    scores = np.full(len(symbols), np.nan)
    scores[pool] = frame.rank(pct=True).to_numpy() @ np.array(list(weights.values()))
    idx = ranked(symbols, np.zeros(len(symbols)), scores)
    return make_plan(symbols, idx, i, h, risk, x, limits=True)


def guarded(plan, row):
    if plan.h <= 3 or row.quant_state == "偏熊" or row.pressure:
        return replace(plan, risk=0.0)
    return plan


def choose(scores):
    return max(WEIGHTS, key=lambda k: round(scores[k]["net_return"] - scores[k]["max_drawdown"], 12))


def run_account(tape, plans, bounds, costs=Fees()):
    first, last = bounds
    run = simulate(tape, plans, first=first, last=last, costs=costs)
    audit(run)
    return run


def baseline(path, dates, first, token):
    if fingerprint(path) != token:
        raise ValueError("原始排名与已发布记录不符")
    by_day = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] == "quant_xgb":
                by_day.setdefault(row["signal"], []).append(row)
    if list(by_day) != list(dates[first:]):
        raise ValueError("排名日历不完整")
    plans = {}
    for i, rows in enumerate(by_day.values(), first):
        if [r["rank"] for r in rows] != ["1", "2", "3"] or len({(r["h"], r["risk"]) for r in rows}) != 1:
            raise ValueError("排名或仓期有误")
        plans[i] = DayPlan(tuple(r["symbol"] for r in rows), int(rows[0]["h"]),
                           float(rows[0]["risk"]), tuple(float(r["limit"]) for r in rows))
    return plans


def variants(symbols, x, market, original):
    plans = {"base": original, "guard": {}}
    for style in WEIGHTS:
        plans[style] = {}
        plans[style + "_rank"] = {}
    for i, p in original.items():
        row = market.iloc[i]
        plans["guard"][i] = guarded(p, row)
        for style in WEIGHTS:
            q = rerank(symbols, x, i, p.h, p.risk, style)
            plans[style + "_rank"][i] = q
            plans[style][i] = guarded(q, row)
    return plans


def evaluate(out, dest):
    if dest.exists():
        raise FileExistsError(f"请指定新的输出目录，避免覆盖研究记录 {dest}")
    book = json.loads((DOCS / "v6-results.json").read_bytes())
    tape, x, market, _, token = read_panel(out)
    if token != book["panel"]:
        raise ValueError("须使用发布版冻结面板")
    bounds = stages(tape)
    first, cut = bounds["selection"]
    original = baseline(out / "top3.csv", tape.dates, first, book["hashes"]["top3.csv"])
    train = variants(tape.symbols, x, market, {i: original[i] for i in range(first, cut)})
    scores = {k: run_account(tape, train[k], bounds["selection"]).stats for k in WEIGHTS}
    winner = choose(scores)
    lock = dict(panel=token, weights=WEIGHTS, choice=winner, selection=scores,
                cutoff=tape.dates[cut], criterion="net_return - max_drawdown")
    dest.mkdir(parents=True)
    write_json(dest / "selection.json", lock)

    later = variants(tape.symbols, x, market, {i: original[i] for i in range(cut, len(tape.dates))})
    plans = {k: {**train[k], **later[k]} for k in ("base", "guard", winner + "_rank", winner)}
    save_rows(dest / "signals.csv", [
        dict(signal=tape.dates[i], h=p.h, risk=p.risk, rank=n + 1, symbol=s, limit=p.liquidity[n])
        for i, p in plans[winner].items() for n, s in enumerate(p.names)
    ])
    report = {}
    for stage, window in bounds.items():
        runs = {k: run_account(tape, plan, window) for k, plan in plans.items()}
        prior = book["stages"][stage]["accounts"]["quant_xgb"]
        if any(runs["base"].stats[k] != prior[k] for k in ("final", "trades", "open_count")):
            raise ValueError(f"{stage} 原策略未复现")
        for field in ("daily", "events", "trades"):
            save_rows(dest / f"{stage}-{field}.csv", [
                dict(model=k, **row) for k, run in runs.items() for row in getattr(run, field)
            ])
        report[stage] = dict(
            first=tape.dates[window[0] + 1], last=tape.dates[window[1]],
            benchmark=benchmark(market, *window),
            accounts={k: dict(r.stats, yearly=annual(r)) for k, r in runs.items()},
            stress={k: run_account(tape, plan, window, STRESS).stats for k, plan in plans.items()},
            paired={k: paired(runs[winner], r) for k, r in runs.items() if k != winner},
        )
    write_json(dest / "comparison.json", dict(**lock, stages=report))
    print(winner, report["validation"]["accounts"][winner]["net_return"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="v6 已冻结的研究目录")
    cli.add_argument("--dest", type=Path, required=True, help="独立复验输出目录")
    args = cli.parse_args()
    evaluate(args.out, args.dest)
