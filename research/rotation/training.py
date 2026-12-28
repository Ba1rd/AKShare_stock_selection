"""五个扩窗净收益回归和四个独立 Rank IC 排序。评分截面与事后可成交性隔离。"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from research.feeds import MEMBERS
from research.rotation.execution import HORIZONS
from research.rotation.features import FACTORS, ENVIRONMENT
from research.rotation.ic import combine, rolling
from research.rotation.panel import read_panel, digest
from research.rotation.universe import ROOT, TRAIN
from study_data import write_json, fingerprint

NET = dict(all2=2, **{f"net{h}": h for h in HORIZONS})
SERIES = (*NET, *(f"ic{h}" for h in HORIZONS))
PARAMS = dict(
    objective="reg:squarederror",
    tree_method="hist",
    max_depth=3,
    eta=0.05,
    min_child_weight=30,
    reg_lambda=10,
    subsample=0.8,
    colsample_bytree=0.8,
    seed=42,
)
ROUNDS = 64


def months(dates):
    cut = dates.index(MEMBERS)
    while cut < len(dates):
        stop = cut + 1
        while stop < len(dates) and dates[stop][:7] == dates[cut][:7]:
            stop += 1
        yield cut, stop
        cut = stop


def matured(eligible, y, exits, first, cut):
    keep = eligible & np.isfinite(y) & (exits >= 0) & (exits < cut)
    keep[:first] = False
    keep[cut:] = False
    return keep


def equal_dates(index):
    counts = np.bincount(index)
    return len(index) / np.count_nonzero(counts) / counts[index]


def population(x, key):
    if key == "all2":
        return x["eligible"]
    if key in ("net2", "net3", "ic2", "ic3"):
        return x["eligible"] & (x["board_tier"] <= 3)
    return x["eligible"] & (x["trend_tier"] == 0)


def model_matrix(x, m):
    shape = x[FACTORS[0]].shape
    panel = np.empty((*shape, len(FACTORS) + len(ENVIRONMENT)), dtype="f4")
    for j, k in enumerate(FACTORS):
        panel[:, :, j] = x[k]
    for j, k in enumerate(ENVIRONMENT, len(FACTORS)):
        panel[:, :, j] = m[k].to_numpy()[:, None]
    return panel


def run_fit(matrix, y, mask, eligible, cut, stop, workers, save=None):
    if mask[cut:].any() or not mask.any():
        raise ValueError("训练期越界或无已兑现的目标")
    day, security = np.nonzero(mask)
    data = xgb.QuantileDMatrix(
        matrix[day, security], label=y[day, security], weight=equal_dates(day), nthread=workers
    )
    fit = xgb.train({**PARAMS, "nthread": workers}, data, ROUNDS)
    active = eligible[cut:stop]
    forecasts = np.full(active.shape, np.nan, dtype="f4")
    forecasts[active] = fit.inplace_predict(matrix[cut:stop][active])
    if save is not None:
        fit.save_model(save)
    if not np.isfinite(forecasts[active]).all():
        raise ValueError("月度净收益预测不完整")
    return forecasts, dict(rows=len(day), days=int(np.count_nonzero(np.bincount(day))))


def signature(panel):
    return digest(
        [
            panel,
            PARAMS,
            ROUNDS,
            FACTORS,
            ENVIRONMENT,
            SERIES,
            TRAIN,
            MEMBERS,
            [version(k) for k in ["numpy", "pandas", "xgboost"]],
            "rotation-net-1",
        ]
    )


def load_batch(folder, tag, token):
    meta = json.loads((folder / f"{tag}.json").read_bytes())
    path = folder / f"{tag}.npz"
    if token != meta["input"] or meta["scores"] != fingerprint(path):
        raise ValueError(f"{tag} 预测输入或结果已变")
    for key, info in meta["models"].items():
        if key not in NET or info["exit_max"] >= meta["first"] or info["rows"] <= 0:
            raise ValueError("训练边界或记录异常")
        if fingerprint(folder / f"{tag}-{key}.ubj") != info["sha256"]:
            raise ValueError("模型文件校验失败")
    if set(meta["models"]) != set(NET):
        raise ValueError("回归模型不完整")
    return meta


def train_months(out, workers=3, through=None):
    tape, x, m, targets, key = read_panel(out, targets=True)
    token = signature(key)
    folder = out / "pred"
    folder.mkdir(parents=True, exist_ok=True)
    matrix = model_matrix(x, m)
    first = int(np.searchsorted(tape.dates, TRAIN))
    cohorts = {key: population(x, key) for key in NET}
    cache = {h: {} for h in HORIZONS}
    for cut, stop in months(tape.dates):
        tag = tape.dates[cut][:7]
        if through and tag > through:
            break
        meta_path = folder / f"{tag}.json"
        if meta_path.exists():
            load_batch(folder, tag, token)
            print(tag, "verified", flush=True)
            continue
        batch, statistics = {}, {}
        for name, h in NET.items():
            y = targets[f"ret{h}"]
            exits = targets[f"exit{h}"]
            mask = matured(cohorts[name], y, exits, first, cut)
            model_path = folder / f"{tag}-{name}.ubj"
            batch[name], info = run_fit(matrix, y, mask, x["eligible"], cut, stop, workers, model_path)
            info.update(exit_max=tape.dates[int(exits[mask].max())], sha256=fingerprint(model_path))
            if name != "all2":
                info["ic"] = rolling(x, y, mask, first, cut, cache[h])
                batch[f"ic{h}"] = combine(
                    x, cut, stop, x["eligible"], info["ic"]["weights"], "strength" if h <= 3 else "r60"
                )
            statistics[name] = info
            print(tag, name, info["rows"], info["exit_max"], flush=True)
        path = folder / f"{tag}.npz"
        np.savez(path, **batch)
        write_json(
            meta_path,
            dict(
                first=tape.dates[cut],
                last=tape.dates[stop - 1],
                input=token,
                scores=fingerprint(path),
                models=statistics,
            ),
        )


def predictions(out, tape, x, token, end):
    """选择期只打开选择期信号对应的月份。"""
    folder = out / "pred"
    matrix = {k: np.full(tape.close.shape, np.nan) for k in SERIES}
    audit = []
    for cut, stop in months(tape.dates):
        if cut > end:
            break
        tag = tape.dates[cut][:7]
        meta = load_batch(folder, tag, signature(token))
        if (meta["first"], meta["last"]) != (tape.dates[cut], tape.dates[stop - 1]):
            raise ValueError("月度边界与日历不符")
        audit.append(meta)
        with np.load(folder / f"{tag}.npz", allow_pickle=False) as a:
            for k in SERIES:
                block = a[k]
                if not np.array_equal(np.isfinite(block), x["eligible"][cut:stop]):
                    raise ValueError(f"{tag} {k} 截面覆盖异常")
                matrix[k][cut:stop] = block
    return matrix, audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=3, choices=range(1, 17))
    cli.add_argument("--through", help="最后一个需要计算的信号月份，YYYY-MM")
    args = cli.parse_args()
    train_months(args.out, args.workers, args.through)
