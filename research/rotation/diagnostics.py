"""探索性诊断，在查看新账户初步表现后定义。独立于 22 个冻结策略和选型。"""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import median

from research.rotation.execution import HORIZONS, simulate
from research.rotation.evidence import audit, cohorts, paired
from research.rotation.experiment import schedule, selection, verify_lock, stages, save_rows
from research.rotation.panel import read_panel
from research.rotation.training import predictions
from research.rotation.universe import ROOT
from study_data import write_json

LOOKBACK = 126


def apply_gate(dates, plans, histories, lookback=LOOKBACK):
    """历史数组从首信号日的本金开始，与从首信号日截取的交易日历同长。"""
    start = min(plans)
    if (
        set(plans) != set(range(start, len(dates)))
        or lookback < 1
        or any(p.h not in histories for p in plans.values())
        or any(len(a) != len(dates) - start for a in histories.values())
    ):
        raise ValueError("模拟账户日历、期限或窗口不完整")
    updated = {}
    log = []
    first = start
    for i in range(start, len(dates)):
        if i > start and dates[i][:7] != dates[i - 1][:7]:
            first = i
        k = first - 1 - start
        plan = plans[i]
        nav = histories[plan.h]
        change = None
        begin = end = None
        if k >= lookback:
            start_nav = nav[k - lookback]
            stop_nav = nav[k]
            if not all(math.isfinite(v) and v > 0 for v in (start_nav, stop_nav)):
                raise ValueError("模拟账户净值无效")
            change = stop_nav / start_nav - 1
            begin = dates[k - lookback + start]
            end = dates[k + start]
        pause = change is not None and change <= 0 and plan.risk > 0
        updated[i] = replace(plan, risk=0.0) if pause else plan
        log.append(
            dict(
                signal=dates[i],
                first=begin,
                last=end,
                h=plan.h,
                change=change,
                original=plan.risk,
                risk=updated[i].risk,
                paused=pause,
            )
        )
    return updated, log


def duration(plans, h):
    return {i: replace(p, h=h) for i, p in plans.items()}


def concentration(trades):
    pnl = sorted(t["pnl"] for t in trades)
    positives = [v for v in pnl if v > 0]
    return dict(
        total=round(math.fsum(pnl), 2),
        best_ten=round(math.fsum(positives[-10:]), 2),
        median=median(t["return"] for t in trades) if trades else None,
    )


def diagnostics(out):
    tape, x, m, _, token = read_panel(out)
    bounds = stages(tape)
    start, end = bounds["continuous"]
    pred, _ = predictions(out, tape, x, token, end)
    plans = schedule(tape, x, m, pred, start, end)
    locked = json.loads((out / "selection.json").read_bytes())
    verify_lock(locked, selection(tape, m, plans))
    histories = {}
    for h in HORIZONS:
        r = simulate(tape, plans[f"net{h}"], first=start, last=end)
        audit(r)
        histories[h] = [r.stats["initial"]] + [d["nav"] for d in r.daily]
    original = plans["quant_xgb"]
    guarded, log = apply_gate(tape.dates, original, histories)
    hashes = {}

    def save(key, rows):
        f = "diagnostic/" + key + ".csv"
        hashes[f] = save_rows(out / f, rows)

    save("decisions", log)
    summary = {}
    for stage, (lo, hi) in bounds.items():
        a = simulate(tape, original, first=lo, last=hi)
        b = simulate(tape, guarded, first=lo, last=hi)
        audit(a)
        audit(b)
        for k, rows in (
            ("daily", b.daily),
            ("trades", b.trades),
            ("events", b.events),
            ("cohorts", cohorts(b)),
        ):
            save(f"{stage}-{k}", rows)
        crossed = {}
        for key in ("net2", "net3"):
            for h in (2, 3):
                run = simulate(tape, duration(plans[key], h), first=lo, last=hi)
                audit(run)
                crossed[f"{key}/{h}"] = dict(stats=run.stats, **concentration(run.trades))
                if h != int(key[-1]):
                    for k, rows in (("daily", run.daily), ("trades", run.trades), ("events", run.events)):
                        save(f"{stage}-{key}-{h}-{k}", rows)
        same = sum(len(set(plans["net2"][i].names) & set(plans["net3"][i].names)) for i in range(lo, hi))
        summary[stage] = dict(
            overlap=same,
            total=3 * (hi - lo),
            cross=crossed,
            paused=sum(r["paused"] for r in log[lo - start : hi - start]),
            base=a.stats,
            guard=b.stats,
            paired=[paired(b, a, size=h) for h in (20, 60)],
        )
        print(
            stage,
            "pause",
            summary[stage]["paused"],
            "guard",
            *(b.stats[k] for k in ("net_return", "trade_win", "max_drawdown", "avg_exposure", "trades")),
            flush=True,
        )
    write_json(
        out / "diagnostics.json",
        dict(
            post_hoc=True,
            panel=token,
            selection=locked["key"],
            lookback=LOOKBACK,
            stages=summary,
            hashes=hashes,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=ROOT)
    diagnostics(cli.parse_args().out)
