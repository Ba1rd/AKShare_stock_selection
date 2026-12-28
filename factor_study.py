"""按 docs/factor-protocol.md 顺序运行 capture、select、validate。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_predictor import walk_forward
from predictor import CANDIDATES, Predictor
from ranking import summarize_ranking
from signals import context_frame
from study_data import (POOLS, REFERENCES, capture, fingerprint, read_manifest, read_series,
                        write_json)
from study_stats import common_days, compare, deployment, select, split_reports


def train_window(symbol, bars, context, start, end):
    """窗口以结果日为准。剔除结束日后的行情，再算指标和标签。"""
    data = bars[bars.date <= end]
    frame = Predictor().add_features(data, context.loc[:end])
    periods = int(frame.date.shift(-1).between(pd.Timestamp(start), pd.Timestamp(end)).sum())
    histories = {}
    for profile in ("legacy", *CANDIDATES):
        view = frame.copy(deep=False)
        view.attrs["profile"] = profile
        histories[profile] = walk_forward(view, periods)["records"]
    print(f"{symbol} {start} 至 {end}，{periods} 个股票交易区间", flush=True)
    return symbol, frame, histories


def read_lock(path, digest):
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock["manifest_sha256"] != digest or lock["candidate"] != select(lock["metrics"]):
        raise ValueError("已冻结的方案或行情快照不匹配")
    return lock


def paired_intervals(candidate, legacy):
    """日内先求均值，按相邻 10 个可比日成块重抽 2000 次，保留股票间相关性。"""
    def daily(histories):
        by_stock = [[(r["score"] - r["actual"])**2 for r in rows] for rows in histories.values()]
        rank = summarize_ranking(histories, 3)
        return np.column_stack((np.mean(by_stock, axis=0), [r["top_rate"] for r in rank["daily"]]))

    delta = daily(candidate) - daily(legacy)
    n = len(delta)
    block = min(n, 10)
    rng = np.random.default_rng(42)
    starts = rng.integers(0, n - block + 1, size=(2000, (n + block - 1) // block))
    draws = (starts[..., None] + np.arange(block)).reshape(2000, -1)[:, :n]
    limits = np.quantile(delta[draws].mean(axis=1), [.025, .975], axis=0)
    return dict(brier_delta=limits[:, 0].tolist(), lift_delta=limits[:, 1].tolist())


def _run_pool(pool, folder, manifest, context, executor, start, end, candidate=None):
    jobs = [executor.submit(train_window, code, read_series(folder, code, manifest), context,
                            start, end) for code in POOLS[pool]]
    scores = {k: {} for k in ("legacy", *CANDIDATES)}
    features = {}
    for job in jobs:
        code, features[code], histories = job.result()
        for profile, records in histories.items():
            scores[profile][code] = records
    days = common_days(scores, start, end)
    metrics, matched = compare(scores, days)
    result = dict(first_prediction=days[0][0], first_outcome=days[0][1],
                  last_prediction=days[-1][0], last_outcome=days[-1][1], metrics=metrics)
    if candidate is not None:
        result["groups"] = split_reports(matched[candidate], features)
        result["intervals95"] = paired_intervals(matched[candidate], matched["legacy"])
    # 逐条明细仅保存在本地，供复核。仓库仅收录汇总和快照校验值。
    individual = [dict(symbol=s, model=k, **r) for k, pool_rows in matched.items()
                  for s, rows in pool_rows.items() for r in rows]
    pd.DataFrame(individual).to_csv(folder.parent / f"{pool}-{start}.csv", index=False)
    return result


def study(stage, out, workers):
    folder = out / "data"
    if stage == "capture":
        capture(folder)
        return
    manifest = read_manifest(folder)
    digest = fingerprint(folder / "manifest.json")
    selection_path = out / "selection.json"
    if stage == "validate":
        lock = read_lock(selection_path, digest)
    context = context_frame({s: read_series(folder, s, manifest) for s in REFERENCES})
    with ProcessPoolExecutor(max_workers=workers) as executor:
        if stage == "select":
            result = _run_pool("default", folder, manifest, context, executor,
                               "2024-01-01", "2024-12-31")
            result.update(candidate=select(result["metrics"]), manifest_sha256=digest)
            write_json(selection_path, result)
            print(f"冻结候选方案 {result['candidate']}")
            return
        pools = {name: _run_pool(name, folder, manifest, context, executor,
                                 "2025-01-01", "2026-12-28", lock["candidate"]) for name in POOLS}
        decision = deployment(lock["metrics"], {key: p["metrics"] for key, p in pools.items()})
        write_json(out / "validation.json", dict(selection_sha256=fingerprint(selection_path),
                                                 decision=decision, pools=pools))
        print(f"默认方案 {decision['default']}，复验条件 {decision['checks']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="定版实验，依次采集、选择、复验")
    parser.add_argument("stage", choices=("capture", "select", "validate"))
    parser.add_argument("--out", type=Path, default=Path("output/factors"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8:
        parser.error("并行数须为 1 到 8")
    try:
        study(args.stage, args.out, args.workers)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
