"""逐股、逐日扩窗。三种模型共用同一特征日，拟合各自可用的历史行。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import pandas as pd

from predictor import Predictor, MIN_TRAIN_ROWS
from signals import context_frame
from study_data import REFERENCES
from research.feeds import DEFAULT_DIR, checked, read_universe, write_table

MODELS = ("legacy", "market@35", "full@35")
START = "2023-12-29"  # 2024 年首个可执行决定使用 2023 年最后一个交易日。
ENGINE = "v4-expanding-20261228"


def bind_key(price_hash, reference_hashes, engine):
    signature = [price_hash, reference_hashes, engine, MODELS, START,
                 [version(s) for s in ("xgboost", "pandas", "numpy")]]
    return sha256(json.dumps(signature).encode()).hexdigest()


def score_prices(bars, ctx, start=START):
    frame = Predictor().add_features(bars, ctx)
    models = {name: Predictor.from_name(name) for name in MODELS}
    all_features = list(dict.fromkeys(f for m in models.values() for f in m.columns(frame)))
    ready = frame[all_features].notna().all(axis=1) & (frame.date >= pd.Timestamp(start))
    records = []
    for idx in frame.index[ready]:
        today = frame.iloc[idx:idx+1].drop(columns="target_up_next")
        # T-1 行目标是 T 日股票收盘，T 行的标签只会出现在以后截点的训练中。
        history = frame.iloc[:idx]
        if len(history) < MIN_TRAIN_ROWS:
            continue
        row = dict(date=today.date.iloc[0])
        for name, model in models.items():
            model.fit(history)
            row[name] = model.predict(today)
            row[name + "_n"] = model.samples
        records.append(row)
    if not records:
        raise ValueError("无三组模型共同可评的交易日")
    return pd.DataFrame(records)


def inputs(out):
    tables = {s: checked(out / "prices" / f"{s}.csv") for s in REFERENCES}
    return context_frame(tables), [t.attrs["sha256"] for t in tables.values()]


def _one(out, symbol, context, refs):
    bars = checked(out / "prices" / f"{symbol}.csv")
    key = bind_key(bars.attrs["sha256"], refs, ENGINE)
    path = out / "scores" / f"{symbol}.csv"
    if path.with_suffix(".json").is_file():
        prior = checked(path)
        if prior.attrs.get("input_key") != key:
            raise ValueError(f"{symbol} 模型或行情已改变，请使用新目录")
        return symbol, len(prior), "复用"
    result = score_prices(bars, context)
    write_table(path, result, "XGBoost", input_key=key)
    return symbol, len(result), "已训练"


def score(out, workers):
    context, refs = inputs(out)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(_one, out, symbol, context, refs)
                 for symbol in read_universe().symbol]
        for i, job in enumerate(as_completed(tasks), start=1):
            print(i, *job.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按股票池逐日训练三套评分")
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    score(args.out, args.workers)
