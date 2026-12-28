"""已看过主复验后的同分敏感性和截面回归。不能参与原有选型。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.rotation.evidence import audit, paired
from research.rotation.execution import simulate
from research.rotation.experiment import save_rows, schedule, selection, stages, verify_lock
from research.rotation.features import FACTORS
from research.rotation.panel import digest, read_panel
from research.rotation.policy import make_plan, tiers
from research.rotation.training import NET, matured, months, population, predictions
from research.rotation.universe import ROOT, TRAIN
from study_data import fingerprint, write_json

BASE = (*NET, "defensive", "quant_xgb")
ALTERNATES = ("reverse", "ridge")
RIDGE = 0.01


def rank_factors(x, names=FACTORS):
    """逐日独立。计算当日秩时不参考买入、卖出或未来的标签。"""
    active = x["eligible"]
    n = active.sum(axis=1)[:, None]
    result = np.empty((*active.shape, len(names)))
    for j, k in enumerate(names):
        ranked = pd.DataFrame(np.where(active, x[k], np.nan)).rank(axis=1).to_numpy()
        result[:, :, j] = (ranked - (n + 1) / 2) * (np.sqrt(12) / np.maximum(1, n))
    return result


def cross_fit(z, eligible, y, exits, first, cut, cache):
    """cache 只在同一模型、同一组输入的扩窗中复用，延期退出会改变入选行。"""
    mask = matured(eligible, y, exits, first, cut)
    count = mask.sum(axis=1)
    included = np.flatnonzero(count >= 10)
    if not len(included):
        raise ValueError("截面训练日不足")
    k = z.shape[-1]
    gram, xy = np.zeros((k, k)), np.zeros(k)
    last = -1
    for i in included:
        row = mask[i]
        stamp = row.tobytes()
        if i not in cache or cache[i][0] != stamp:
            a = z[i, row]
            b = y[i, row]
            a = a - a.mean(axis=0)
            b = b - b.mean()
            cache[i] = (stamp, a.T @ a / count[i], a.T @ b / count[i], int(exits[i, row].max()))
        _, xx, prod, closed = cache[i]
        gram += xx
        xy += prod
        last = max(last, closed)
    beta = np.linalg.solve(gram / len(included) + RIDGE * np.eye(k), xy / len(included))
    if not np.isfinite(beta).all() or last >= cut:
        raise ValueError("截面系数或训练边界错误")
    return beta, dict(rows=int(count[included].sum()), days=len(included), last=last)


def cutoff(numbers, tier, values):
    """仅同层同分时比较证券代码。六位代码的数值顺序与字典序相同。"""
    pool = np.flatnonzero(np.isfinite(values))
    if len(pool) < 3:
        raise ValueError("不足三只")

    def order(direction):
        return pool[np.lexsort((direction * numbers[pool], -values[pool], tier[pool]))]

    ranked = order(1)
    j = ranked[2]
    same = (tier[ranked] == tier[j]) & (values[ranked] == values[j])
    return dict(
        top=tuple(map(int, ranked[:3])),
        reverse=tuple(map(int, order(-1)[:3])),
        pool=int(same.sum()),
        lost=int(same[3:].sum()),
        flat=bool(np.ptp(values[pool]) == 0),
    )


def shadow(plan, symbols, idx, i, x):
    return make_plan(symbols, idx, i, plan.h, plan.risk, x, plan.liquidity is not None)


def count_ties(records, first, last):
    selected = [records[i] for i in range(first, last)]
    active = [r for r in selected if r["risk"] > 0]
    return dict(
        days=len(selected),
        active=len(active),
        ties=sum(r["lost"] > 0 for r in selected),
        active_ties=sum(r["lost"] > 0 for r in active),
        flat=sum(r["flat"] for r in selected),
        ridge_ties=sum(r["ridge_lost"] > 0 for r in selected),
    )


def fit_all(tape, x, targets):
    z = rank_factors(x)
    first = int(np.searchsorted(tape.dates, TRAIN))
    models = {}
    scores = {}
    for key, h in NET.items():
        eligible = population(x, key)
        y, exits = targets[f"ret{h}"], targets[f"exit{h}"]
        values = np.full(eligible.shape, np.nan)
        cache = {}
        for cut, stop in months(tape.dates):
            beta, counts = cross_fit(z, eligible, y, exits, first, cut, cache)
            values[cut:stop] = z[cut:stop] @ beta
            tag = tape.dates[cut]
            counts["exit_max"] = tape.dates[counts.pop("last")]
            models.setdefault(tag, {})[key] = dict(
                **counts, coefficients=dict(zip(FACTORS, beta.tolist(), strict=True))
            )
        scores[key] = values
        print(key, len(models), flush=True)
    return scores, models


def alternatives(key, original, symbols, x, pred, scores):
    orders = {k: {} for k in ALTERNATES}
    info = {}
    codes = np.array(symbols, dtype="i8")
    zero = np.zeros(len(codes), dtype="i1")
    for i, plan in original.items():
        scorer = key if key == "all2" else f"net{plan.h}"
        levels = zero if key == "all2" else tiers(x, plan.h)[i]
        result = cutoff(codes, levels, pred[scorer][i])
        ridge = cutoff(codes, levels, scores[scorer][i])
        if tuple(symbols[j] for j in result["top"]) != plan.names or not np.array_equal(
            np.isfinite(pred[scorer][i]), np.isfinite(scores[scorer][i])
        ):
            raise ValueError("不能复现原始排序或候选不同")
        result.pop("top")
        reverse = result.pop("reverse")
        orders["reverse"][i] = shadow(plan, symbols, reverse, i, x)
        orders["ridge"][i] = shadow(plan, symbols, ridge["top"], i, x)
        info[i] = dict(**result, risk=plan.risk, ridge_lost=ridge["lost"])
    return orders, info


def replay(out):
    tape, x, m, y, token = read_panel(out, targets=True)
    end = len(tape.dates) - 1
    first = stages(tape)["continuous"][0]
    pred, training = predictions(out, tape, x, token, end)
    original = schedule(tape, x, m, pred, first, end)
    lock = selection(tape, m, original)
    verify_lock(json.loads((out / "selection.json").read_bytes()), lock)
    book = json.loads((out / "results.json").read_bytes())
    if (
        lock["choice"] != "defensive"
        or book["panel"] != token
        or book["selection"] != lock["key"]
        or digest(training) != book["training"]
    ):
        raise ValueError("需要原始研究对应的市场和模型")
    scores, models = fit_all(tape, x, y)
    hashes = {}

    def save(name, rows):
        path = "ranking/" + name + ".csv"
        hashes[path] = save_rows(out / path, rows)

    records = []
    results = {stage: {} for stage in stages(tape)}
    for key in BASE:
        plans, flags = alternatives(key, original[key], tape.symbols, x, pred, scores)
        for i, info in flags.items():
            row = dict(model=key, signal=tape.dates[i], h=original[key][i].h, **info)
            for name, seq in {"base": original[key], **plans}.items():
                for j, s in enumerate(seq[i].names, 1):
                    row[f"{name}{j}"] = s
            records.append(row)
        for stage, (a, b) in stages(tape).items():

            def run(seq):
                r = simulate(tape, seq, first=a, last=b)
                audit(r)
                return r

            ref = run(original[key])
            if any(v != book["stages"][stage]["accounts"][key][k] for k, v in ref.stats.items()):
                raise ValueError("原始账户与已发布结果不一致")
            summary = dict(counts=count_ties(flags, a, b), base=ref.stats)
            for name, seq in plans.items():
                r = run(seq)
                summary[name] = dict(stats=r.stats, paired=[paired(r, ref, size=n) for n in (20, 60)])
                for part in ("daily", "events", "trades"):
                    save(f"{stage}-{key}-{name}-{part}", getattr(r, part))
            results[stage][key] = summary
    save("orders", records)
    write_json(
        out / "ranking.json",
        dict(
            post_hoc=True,
            panel=token,
            selection=lock["key"],
            training=book["training"],
            reference=fingerprint(out / "results.json"),
            stages=results,
            models=models,
            hashes=hashes,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=ROOT)
    replay(cli.parse_args().out)
