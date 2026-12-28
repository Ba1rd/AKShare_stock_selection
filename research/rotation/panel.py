"""整理固定截面的日线，缺失与停牌分开。输出以日期、名单行号索引的数组。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.feeds import AS_OF, checked, normalize_raw
from research.scoring import inputs
from research.rotation.universe import FIRST, ROOT, MARKETS, raw_checked, read_pool, verified_listings
from research.rotation.execution import Tape, HORIZONS, labels, RETIREMENT
from study_data import write_json, fingerprint


def column(data, calendar, ipo, end):
    d = data.copy()
    if end:
        dead = calendar >= pd.Timestamp(end)
        if ((d.date >= pd.Timestamp(end)) & d.tradestatus.ne(0)).any():
            raise ValueError("摘牌后仍有交易")
        d = d[d.date < pd.Timestamp(end)].copy()
    else:
        dead = np.zeros(len(calendar), dtype=bool)
    expected = (calendar >= pd.Timestamp(ipo)) & ~dead
    if not calendar[expected].equals(pd.DatetimeIndex(d.date)):
        raise ValueError("交易日缺失、乱序或多余")
    # 部分新股首日没有昨日收盘，首日不产生可用交易信号。
    first = (d.date == pd.Timestamp(ipo)) & (d.preclose.eq(0) | d.preclose.isna())
    d.loc[first, "preclose"] = d.loc[first, "open"]
    d = normalize_raw(d)
    if ((d.tradestatus == 0) & d.volume.ne(0)).any() or ((d.tradestatus == 1) & d.volume.le(0)).any():
        raise ValueError("停牌状态与成交股数冲突")

    def expand(v, kind):
        out = np.zeros(len(expected), dtype=kind)
        out[expected] = np.asarray(v)
        return out

    fields = {
        "dead": dead,
        "trading": expand(d.tradestatus, bool),
        "st": expand(d.isST, bool),
        "volume": expand(d.volume, "i8"),
    }
    for key in ["open", "close", "preclose", "high", "low"]:
        value = np.asarray(d[key]) * 100
        if not np.allclose(value, np.rint(value), rtol=0, atol=0.00001):
            raise ValueError("价格精度超过分")
        fields["pre" if key == "preclose" else key] = expand(np.rint(value), "i4")
    return fields


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def save_arrays(folder, values):
    folder.mkdir(exist_ok=True, parents=True)
    result = {}
    for name, array in values.items():
        path = folder / (name + ".npy")
        np.save(path, array, allow_pickle=False)
        result[name] = fingerprint(path)
    return result


def arrays(folder, hashes, verify=True):
    result = {}
    for name, sig in hashes.items():
        path = folder / (name + ".npy")
        if verify and sig != fingerprint(path):
            raise ValueError(f"{name} 矩阵校验失败")
        result[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    return result


def references(out):
    ctx, refs = inputs(out)
    ctx = ctx.loc[FIRST:AS_OF].copy()
    amounts = []
    if (
        ctx.index[0] != pd.Timestamp(FIRST)
        or ctx.index[-1] != pd.Timestamp(AS_OF)
        or ctx.mkt_close.isna().any()
    ):
        raise ValueError("参考日历区间异常")
    for code in MARKETS:
        table = checked(out / "amounts" / f"{code}.csv")
        refs.append(table.attrs["sha256"])
        if not pd.DatetimeIndex(table.date).equals(ctx.index) or not table.amount.gt(0).all():
            raise ValueError("市场成交额缺失")
        amounts.append(table.set_index("date").amount)
    return ctx, sum(amounts), refs


def pack(out):
    from research.rotation.features import indicators, market_frame

    pool = read_pool()
    symbols = tuple(pool.symbol)
    basic = pd.read_csv(out / "basic.csv", dtype=str)
    listing = verified_listings(basic, symbols)
    ctx, amount, refs = references(out)
    dates = tuple(ctx.index.strftime("%Y-%m-%d"))
    fields, source = {}, {}
    for j, s in enumerate(symbols):
        d = raw_checked(out / "baostock" / (s + ".csv"))
        source[s] = d.attrs["sha256"]
        try:
            part = column(d, ctx.index, *listing[s])
        except ValueError as e:
            raise ValueError(f"{s} {e}") from e
        if not fields:
            fields = {k: np.empty((len(dates), len(symbols)), dtype=v.dtype) for k, v in part.items()}
        for k, v in part.items():
            fields[k][:, j] = v
        if j % 250 == 0:
            print("bars", j, s, flush=True)
    raw = [fields.pop(k) for k in ("high", "low", "volume")]
    tape = Tape(dates, symbols, **fields)
    folder = out / "panel"
    tape_hash = save_arrays(folder / "tape", fields)
    features = indicators(tape, *raw, ctx)
    market = market_frame(features, ctx, amount)
    feature_hash = save_arrays(folder / "x", features)
    market.to_csv(folder / "market.csv", lineterminator="\n", index_label="date")
    print("features", len(feature_hash), flush=True)
    y_hash = {}
    for h in HORIZONS:
        y, exit_day = labels(tape, h)
        y_hash.update(save_arrays(folder / "y", {f"ret{h}": y, f"exit{h}": exit_day}))
        print("net", h, int(np.isfinite(y).sum()), flush=True)
    manifest = dict(
        dates=dates,
        symbols=symbols,
        listings=listing,
        retirement=fingerprint(RETIREMENT),
        raw=source,
        refs=refs,
        tape=tape_hash,
        features=feature_hash,
        labels=y_hash,
        market=fingerprint(folder / "market.csv"),
    )
    write_json(folder / "index.json", manifest)
    return digest(manifest)


def read_panel(out, targets=False):
    folder = out / "panel"
    meta = json.loads((folder / "index.json").read_bytes())
    if list(read_pool().symbol) != meta["symbols"] or fingerprint(folder / "market.csv") != meta["market"]:
        raise ValueError("股票池或市场数据校验失败")
    if meta.get("retirement") != fingerprint(RETIREMENT):
        raise ValueError("退市整理日期已变，需重建研究数据")
    tape = Tape(tuple(meta["dates"]), tuple(meta["symbols"]), **arrays(folder / "tape", meta["tape"]))
    features = arrays(folder / "x", meta["features"])
    market = pd.read_csv(folder / "market.csv", index_col="date", parse_dates=["date"])
    if tuple(market.index.strftime("%Y-%m-%d")) != tape.dates:
        raise ValueError("环境交易日未对齐")
    y = arrays(folder / "y", meta["labels"]) if targets else {}
    return tape, features, market, y, digest(meta)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=ROOT)
    print(pack(cli.parse_args().out))
