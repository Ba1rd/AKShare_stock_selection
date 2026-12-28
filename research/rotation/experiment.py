"""生成日计划并锁定选择期。验证和全期账户在选择记录通过复算之后才运行。"""

from collections import defaultdict, Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.broker import Fees, ZERO
from research.feeds import MEMBERS, AS_OF, checked, exchange_code
from research.results import CUT, STRESS
from research.scoring import MODELS, ENGINE, bind_key
from research.rotation.evidence import cohorts, conditional
from research.rotation.context import activity
from research.rotation.execution import DayPlan, simulate
from research.rotation.evidence import audit, settlement, attribution, paired, annual, benchmark, ic_report
from research.rotation.panel import digest, read_panel
from research.rotation.policy import ranked, VARIANTS, decisions, make_plan, tiers
from research.rotation.training import predictions, population, SERIES, align_training
from research.rotation.universe import ROOT, read_pool
from study_data import REFERENCES, fingerprint, write_json


def stages(tape):
    start = tape.dates.index(MEMBERS)
    pivot = tape.dates.index(CUT)
    end = len(tape.dates) - 1
    return dict(selection=(start, pivot), validation=(pivot, end), continuous=(start, end))


def bound(stats):
    return max(VARIANTS, key=lambda k: round(stats[k]["net_return"] - stats[k]["max_drawdown"], 12))


def selection(tape, m, plans):
    first, last = stages(tape)["selection"]
    # 只绑定会影响选择期交易的输入。末日生成的计划从下一年才开始执行。
    key = sha256()
    key.update(digest([tape.dates[first : last + 1], tape.symbols, vars(Fees()), VARIANTS]).encode())
    for field in ("open", "close", "pre", "trading", "st", "dead"):
        key.update(np.ascontiguousarray(getattr(tape, field)[first : last + 1]).tobytes())
    for mask in tape.retirement:
        key.update(np.ascontiguousarray(mask[first : last + 1]).tobytes())
    key.update(m.iloc[first:last].to_csv(index=False, lineterminator="\n").encode())
    stats = {}
    for k in VARIANTS:
        plan = plans[k]
        key.update(digest([vars(plan[i]) for i in range(first, last)]).encode())
        run = simulate(tape, plan, first=first, last=last)
        audit(run)
        stats[k] = {**run.stats, **settlement(run)}
    return dict(
        choice=bound(stats),
        key=key.hexdigest(),
        first=tape.dates[first + 1],
        last=tape.dates[last],
        stats=stats,
    )


def verify_lock(locked, rebuilt):
    if locked != rebuilt:
        raise ValueError("选择记录或交易输入已变，停止复验")


def score_column(d, dates, necessary):
    if not d.date.is_unique or not d.date.is_monotonic_increasing or not d.date.isin(dates).all():
        raise ValueError("评分日期有误")
    data = d.set_index("date")[list(MODELS)].reindex(dates).to_numpy(dtype=float, copy=True)
    valid = np.isfinite(data).all(axis=1) & (data >= 0).all(axis=1) & (data <= 1).all(axis=1)
    if (necessary & ~valid).any():
        missing = dates[np.flatnonzero(necessary & ~valid)[0]]
        raise ValueError(f"{missing.date()} 正常交易日缺少有效 v5 评分")
    data[~necessary] = np.nan
    return data


def reference_panel(out, tape, x):
    first = tape.dates.index(MEMBERS)
    days = pd.DatetimeIndex(pd.to_datetime(tape.dates[first:]))
    refs = [checked(out / "prices" / f"{s}.csv").attrs["sha256"] for s in REFERENCES]
    matrices = {k: np.full(tape.close.shape, np.nan) for k in MODELS}
    hashes = {}
    for j, s in enumerate(tape.symbols):
        f = out / "prices" / f"{s}.csv"
        meta = json.loads(f.with_suffix(".json").read_bytes())
        if fingerprint(f) != meta["sha256"]:
            raise ValueError(f"{s} 复权行情指纹已变")
        d = checked(out / "scores" / f"{s}.csv")
        if d.attrs["input_key"] != bind_key(meta["sha256"], refs, ENGINE):
            raise ValueError(f"{s} 复权行情与评分不符")
        hashes[s] = d.attrs["sha256"]
        required = (
            tape.trading[first:, j]
            & ~tape.restricted[first:, j]
            & ~tape.dead[first:, j]
            & x["regular"][first:, j]
        )
        try:
            values = score_column(d, days, required)
        except ValueError as exc:
            raise ValueError(f"{s} {exc}") from exc
        for i, k in enumerate(MODELS):
            matrices[k][first:, j] = values[:, i]
    return matrices, digest(hashes)


def flatten_reference(tape, values, first, last):
    zero = np.zeros(len(tape.symbols))
    result = {key: {} for key in MODELS}
    for key in MODELS:
        for i in range(first, last + 1):
            idx = ranked(tape.symbols, zero, values[key][i])
            result[key][i] = DayPlan(tuple(tape.symbols[j] for j in idx), 2)
    return result


def schedule(tape, x, m, pred, first, last):
    out = defaultdict(dict)
    for i in range(first, last + 1):
        for k, plan in decisions(tape, x, m, pred, i).items():
            out[k][i] = plan
    return dict(out)


def attach_reference(tape, x, new, old, chosen):
    names = {s: i for i, s in enumerate(tape.symbols)}
    both = {**old, **new}
    for dest, src, limited in [("matched", chosen, False), ("matched_quant", "quant", True)]:
        both[dest] = {}
        for i, p in new[src].items():
            idx = tuple(names[s] for s in old["market@35"][i].names)
            both[dest][i] = make_plan(tape.symbols, idx, i, p.h, p.risk, x, limited)
    return both


def add_controls(tape, x, plans, blind_pred):
    """固定仓位乘数，分别保留原回归和屏蔽两列成交额的回归。"""
    fixed, blind = {}, {}
    for i, plan in plans["quant_xgb"].items():
        sizing = plans["no_volume"][i]
        if sizing.h != plan.h:
            raise ValueError("同仓期对照持有期限不符")
        fixed[i] = DayPlan(plan.names, plan.h, sizing.risk, plan.liquidity)
        idx = ranked(tape.symbols, tiers(x, plan.h)[i], blind_pred[f"blind{plan.h}"][i])
        blind[i] = make_plan(tape.symbols, idx, i, plan.h, sizing.risk, x, True)
    plans.update(fixed_xgb=fixed, blind_xgb=blind)


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, encoding="utf-8-sig", index=False, lineterminator="\n")
    return fingerprint(path)


def save_top(out, tape, x, m, plans, pred, chosen):
    where = {s: j for j, s in enumerate(tape.symbols)}
    rows = []
    days = tape.dates
    for key, sequence in plans.items():
        for i, plan in sequence.items():
            h = plan.h
            ref = (
                key
                if key in MODELS or key == "all2"
                else "market@35"
                if key.startswith("matched")
                else f"ic{h}"
                if key in ("quant", "no_volume") or key.startswith("ic")
                else f"blind{h}"
                if key == "blind_xgb"
                else f"net{h}"
            )
            for n, s in enumerate(plan.names):
                j = where[s]
                item = dict(
                    model=key,
                    signal=days[i],
                    rank=n + 1,
                    symbol=s,
                    code=exchange_code(s, days[i]),
                    scorer=ref,
                    score=float(pred[ref][i, j]),
                    h=h,
                    risk=plan.risk,
                    state=m.state.iloc[i],
                    quant_state=m.quant_state.iloc[i],
                    planned_buy=days[i + 1] if i + 1 < len(days) else None,
                    planned_sell=days[i + h] if i + h < len(days) else None,
                    board_tier=int(x["board_tier"][i, j]),
                    trend_tier=int(x["trend_tier"][i, j]),
                    streak=int(x["streak"][i, j]),
                    limit=plan.liquidity[n] if plan.liquidity else None,
                )
                if not np.isfinite(item["score"]):
                    raise ValueError("入选的股票没有分数")
                rows.append(item)
    return save_rows(out / "top3.csv", rows)


def summarize(tape, x, m, plans, first, last, run):
    states = dict(zip(tape.dates, m.state, strict=True))
    regimes = dict(zip(tape.dates, m.quant_state, strict=True))
    sources = dict(read_pool().itertuples(index=False, name=None))
    by_name = {s: j for j, s in enumerate(tape.symbols)}
    selected = Counter()
    board, trend = Counter(), Counter()
    capacity = Counter()
    for i in range(first, last):
        p = plans[i]
        selected[str(p.h) if p.risk > 0 else "watch"] += 1
        for name in p.names:
            j = by_name[name]
            group = board if p.h <= 3 else trend
            group[str(int(x["board_tier" if p.h <= 3 else "trend_tier"][i, j]))] += 1
            capacity[sources[name]] += 1
    return dict(
        **run.stats,
        **settlement(run),
        annual=annual(run),
        market=attribution(run, states),
        regime=attribution(run, regimes),
        pool=attribution(run, sources, "symbol"),
        picks=dict(capacity),
        periods=dict(selected),
        board_tiers=dict(board),
        trend_tiers=dict(trend),
    )


def check_costs(tape, plans, first, last):
    tests = {}
    for tag, fees in [("free", ZERO), ("slip15", STRESS)]:
        run = simulate(tape, plans, first=first, last=last, costs=fees)
        audit(run)
        tests[tag] = {
            k: run.stats[k] for k in ["net_return", "trade_win", "max_drawdown", "trades", "turnover"]
        }
    return tests


def evaluate_stage(out, tape, x, m, targets, pred, plans, chosen, stage, bounds, hashes):
    first, last = bounds
    stats, runs, tests, diagnosis, groups = {}, {}, {}, {}, {}
    for key, sequence in plans.items():
        run = simulate(tape, sequence, first=first, last=last)
        audit(run)
        runs[key] = run
        stats[key] = summarize(tape, x, m, sequence, first, last, run)
        groups[key] = cohorts(run)
        rel = f"{stage}/{key}-cohorts.csv"
        hashes[rel] = save_rows(out / rel, groups[key])
        for part in ("daily", "events", "trades"):
            rel = f"{stage}/{key}-{part}.csv"
            hashes[rel] = save_rows(out / rel, getattr(run, part))
        tests[key] = check_costs(tape, sequence, first, last)
    comparisons = {}
    for key, base in [
        (chosen, "matched"),
        ("quant", "no_volume"),
        ("quant", "quant_xgb"),
        ("quant_xgb", "fixed_xgb"),
        ("fixed_xgb", "blind_xgb"),
        ("quant_xgb", "blind_xgb"),
        ("quant_xgb", "matched_quant"),
        ("quant", "matched_quant"),
        ("quant", chosen),
        ("net2", "all2"),
    ] + [(k, b) for k in (chosen, "quant", "quant_xgb", "all2") for b in MODELS]:
        comparisons[f"{key}/{base}"] = [paired(runs[key], runs[base], size=n) for n in [20, 60]]
    for key in (*MODELS, *SERIES):
        h = 2 if key in MODELS else int(key[3:] if key.startswith(("net", "all")) else key[2:])
        mask = x["eligible"] if key in MODELS else population(x, key)
        diagnosis[key] = ic_report(pred[key], targets[f"ret{h}"], targets[f"exit{h}"], mask, first, last)
    return dict(
        first=tape.dates[first + 1],
        last=tape.dates[last],
        benchmark=benchmark(m, first, last),
        accounts=stats,
        conditional=conditional(m, groups, first, last),
        activity=activity(m.iloc[first:last]),
        costs=tests,
        paired=comparisons,
        sorts=diagnosis,
    )


def check_legacy(out, tape, ref, gold):
    """核对旧池信号与已保存的 v5 日榜。使用同一执行引擎核对旧账。"""
    first, last = stages(tape)["continuous"]
    expected = pd.read_csv(gold / "top3.csv", dtype={"symbol": str})
    zero = np.zeros(200)
    checks = {}
    for k in MODELS:
        dayplans = {}
        for i in range(first, last + 1):
            names = ranked(tape.symbols[:200], zero, ref[k][i, :200])
            dayplans[i] = DayPlan(tuple(tape.symbols[j] for j in names), 2)
        names = [s for p in dayplans.values() for s in p.names]
        old = expected.loc[expected.model == k].sort_values(["signal", "rank"])
        if old.symbol.tolist() != names or old.signal.tolist() != [
            tape.dates[i] for i in dayplans for _ in range(3)
        ]:
            raise ValueError(f"{k} 旧池前 3 名偏移")
        run = simulate(tape, dayplans, first=first, last=last)
        audit(run)
        base = pd.read_csv(gold / "continuous" / k / "base" / "daily.csv")
        actual = pd.DataFrame(run.daily)
        if not actual.date.equals(base.date):
            raise ValueError("旧账日期不一致")
        delta = (actual.nav - base.nav).abs()
        checks[k] = dict(
            old_final=float(base.nav.iloc[-1]),
            new_final=float(actual.nav.iloc[-1]),
            max_abs_nav_change=round(float(delta.max()), 2),
            changed_days=int((delta > 0.005).sum()),
            positions=len(names),
            net_return=run.stats["net_return"],
            max_drawdown=run.stats["max_drawdown"],
            trade_win=run.stats["trade_win"],
        )
    return checks


def evaluate(out, stage, gold=None):
    tape, x, m, y, token = read_panel(out, targets=stage == "validate")
    if tape.dates[-1] != AS_OF:
        raise ValueError("回测截止日不符")
    first, pivot = stages(tape)["selection"]
    end = pivot - 1 if stage == "select" else len(tape.dates) - 1
    pred, training = predictions(out, tape, x, token, end)
    new = schedule(tape, x, m, pred, first, end)
    lock = selection(tape, m, new)
    lock_path = out / "selection.json"
    if stage == "select":
        if lock_path.exists():
            verify_lock(json.loads(lock_path.read_bytes()), lock)
        else:
            write_json(lock_path, lock)
        print(lock["choice"], lock["key"], flush=True)
        return
    if stage != "validate":
        raise ValueError("无效阶段")
    verify_lock(json.loads(lock_path.read_bytes()), lock)
    choice = lock["choice"]
    blind, controlled = predictions(out, tape, x, token, end, blind=True)
    align_training(training, controlled)
    add_controls(tape, x, new, blind)
    pred.update(blind)
    ref, ref_key = reference_panel(out, tape, x)
    checks = check_legacy(out, tape, ref, gold) if gold else {}
    old = flatten_reference(tape, ref, first, end)
    plans = attach_reference(tape, x, new, old, choice)
    pred.update(ref)
    hashes = {"top3.csv": save_top(out, tape, x, m, plans, pred, choice)}
    all_stats = {}
    for name, bounds in stages(tape).items():
        all_stats[name] = evaluate_stage(out, tape, x, m, y, pred, plans, choice, name, bounds, hashes)
        print(name, "accounts", len(plans), flush=True)
    for k in VARIANTS:
        actual = all_stats["selection"]["accounts"][k]
        if any(actual[q] != v for q, v in lock["stats"][k].items()):
            raise ValueError("复验重放与锁不符")
    book = dict(
        version="v6.0.0",
        as_of=AS_OF,
        choice=choice,
        selection=lock["key"],
        panel=token,
        reference=ref_key,
        training=digest(training),
        ablation=digest(controlled),
        hashes=hashes,
        checks=checks,
        stages=all_stats,
    )
    write_json(out / "training.json", training)
    write_json(out / "ablation.json", controlled)
    write_json(out / "results.json", book)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["select", "validate"])
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--gold", type=Path, help="旧池的 v5 输出目录，可选")
    args = cli.parse_args()
    evaluate(args.out, args.stage, args.gold)
