"""原版 v5 等价扩窗。按日复用数组，模型、列序、样本及种子保持不变。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import socket
import time

import numpy as np
import pandas as pd
from xgboost import DMatrix, train

from predictor import MIN_TRAIN_ROWS, Predictor
from research.feeds import AS_OF, _frame, checked, exchange_code, write_table
from research.scoring import ENGINE, MODELS, START, bind_key, inputs


def expanding(bars, ctx, start=START):
    f = Predictor().add_features(bars, ctx)
    models = {key: Predictor.from_name(key) for key in MODELS}
    fields = list(dict.fromkeys(k for m in models.values() for k in m.columns(f)))
    if not set(fields).issubset(f):
        raise ValueError("缺少 v5 大盘或基金行情")
    ix = np.flatnonzero(f[fields].notna().all(axis=1) & (f.date >= pd.Timestamp(start)))
    ix = ix[ix >= MIN_TRAIN_ROWS]
    if not len(ix):
        raise ValueError("无三组模型共同可评的交易日")
    result = pd.DataFrame({"date": f.date.iloc[ix].to_numpy()})
    for key, m in models.items():
        x = np.ascontiguousarray(f[m.columns(f)], dtype="f4")
        valid = np.flatnonzero(m.usable(f))
        features = x[valid]
        y = f.target_up_next.to_numpy(dtype="f4")[valid]
        counts = np.searchsorted(valid, ix)
        pos = np.cumsum(y, dtype="i8")
        if counts[0] < MIN_TRAIN_ROWS or pos[counts[0] - 1] in (0, counts[0]):
            raise ValueError("样本不足或类别缺失")
        if not np.isfinite(features).all() or not np.isfinite(x[ix]).all():
            raise ValueError("特征无效")
        scores = []
        for i, n in zip(ix, counts, strict=True):
            data = DMatrix(features[:n], label=y[:n], nthread=1)
            params = dict(
                max_depth=2,
                learning_rate=0.05,
                min_child_weight=max(1, min(20, int(n) // 20)),
                reg_lambda=10,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                seed=42,
                nthread=1,
                objective="binary:logistic",
            )
            fit = train(params, data, 40)
            raw = float(fit.inplace_predict(x[i : i + 1])[0])
            prior = int(pos[n - 1]) / int(n)
            scores.append(m.weight * raw + (1 - m.weight) * prior)
        result[key] = scores
        result[key + "_n"] = counts
    return result


def recover_adjusted(data):
    """供应商后复权出现非正数时改取另一来源整段日线，成交股数转手。"""
    data = data.copy()
    data["date"] = pd.to_datetime(data.date)
    flags = pd.to_numeric(data.tradestatus)
    volume = pd.to_numeric(data.volume, errors="raise")
    if (
        not flags.isin([0, 1]).all()
        or (flags.eq(0) & volume.gt(0)).any()
        or data.date.duplicated().any()
        or not data.date.is_monotonic_increasing
        or data.date.isna().any()
        or data.date.max() > pd.Timestamp(AS_OF)
    ):
        raise ValueError("替代行情无效")
    d = data.loc[flags.eq(1), ["date", "open", "close", "high", "low", "volume"]].reset_index(drop=True)
    cols = d.columns[1:]
    d[cols] = d[cols].astype(float)
    if (
        d.empty
        or not np.isfinite(d[cols]).all().all()
        or (d[cols] <= 0).any().any()
        or (d.low > d[["open", "close"]].min(axis=1)).any()
        or (d.high < d[["open", "close"]].max(axis=1)).any()
    ):
        raise ValueError("替代价格或成交量异常")
    d["volume"] /= 100
    return d


def fallback(out, symbols):
    import baostock as bs

    socket.setdefaulttimeout(30)
    if bs.login().error_code != "0":
        raise RuntimeError("BaoStock 登录失败")
    try:
        for s in symbols:
            path = out / "prices" / f"{s}.csv"
            if path.with_suffix(".json").exists():
                checked(path)
                continue
            code = ("sh." if s[0] == "6" else "sz.") + exchange_code(s, AS_OF)
            rows = _frame(
                bs.query_history_k_data_plus(
                    code,
                    "date,open,close,high,low,volume,tradestatus",
                    start_date="2018-01-01",
                    end_date=AS_OF,
                    frequency="d",
                    adjustflag="1",
                )
            )
            d = recover_adjusted(rows)
            write_table(path, d, "BaoStock 后复权")
            print("HFQ", s, len(d), d.date.iloc[-1], flush=True)
    finally:
        bs.logout()


def score_one(out, s, context, refs):
    bars = checked(out / "prices" / f"{s}.csv")
    key = bind_key(bars.attrs["sha256"], refs, ENGINE)
    path = out / "scores" / f"{s}.csv"
    if path.with_suffix(".json").exists():
        prior = checked(path)
        if prior.attrs.get("input_key") != key:
            raise ValueError(f"{s} 评分输入已变")
        return s, len(prior), "复用"
    df = expanding(bars, context)
    write_table(path, df, "XGBoost", input_key=key)
    return s, len(df), "训练"


def calculate(out, syms, workers):
    context, refs = inputs(out)
    start = time.monotonic()
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        jobs = {executor.submit(score_one, out, s, context, refs): s for s in syms}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                print(i, round(time.monotonic() - start, 2), *job.result(), flush=True)
            except Exception as exc:
                print(jobs[job], "FAIL", str(exc)[:160], flush=True)
                failed.append(jobs[job])
    if failed:
        raise ValueError(f"评分失败 {failed}")


if __name__ == "__main__":
    from pathlib import Path
    from research.rotation.universe import ROOT, read_pool

    cli = argparse.ArgumentParser()
    cli.add_argument("kind", choices=["fallback", "scores"])
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = cli.parse_args()
    symbols = read_pool().symbol.tolist()
    if args.kind == "fallback":
        fallback(args.out, symbols)
    else:
        calculate(args.out, symbols, args.workers)
