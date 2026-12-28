"""研究专用的本地快照。网页仍只用内存，不自动保存访客输入。"""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from evaluate_predictor import get_stock_list
from signals import ETFS, INDEX

END = "20261228"
DOCS = Path(__file__).resolve().parent / "docs"
POOLS = {name: get_stock_list(DOCS / f"{name}-pool.txt")
         for name in ("default", "validation", "holdout")}
REFERENCES = (INDEX, *ETFS)
SYMBOLS = [s for pool in POOLS.values() for s in pool]
if any(len(pool) != 8 for pool in POOLS.values()) or len(set(SYMBOLS)) != 24:
    raise ValueError("实验要求三个互不重叠的 8 股票池")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def capture(folder: Path):
    """同目录的清单已发布后拒绝覆盖，以便用相同行情重复验证。"""
    import market

    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "manifest.json").exists():
        raise ValueError("已有完整快照，请复用或选择新目录")
    meta = {}
    for symbol in (*REFERENCES, *SYMBOLS):
        fetch = market.fetch_reference if symbol in REFERENCES else market.fetch_daily
        bars = fetch(symbol, end_date=END)
        if bars.attrs.get("stale") or bars.date.iloc[-1] != pd.Timestamp(END):
            raise ValueError(f"{symbol} 行情滞后或截止日不匹配")
        path = folder / f"{symbol}.csv"
        bars.to_csv(path, index=False, lineterminator="\n")
        meta[symbol] = dict(source=bars.attrs["source"], rows=len(bars),
                            start=str(bars.date.iloc[0].date()), sha256=fingerprint(path))
        print(f"{symbol} {len(bars)} 行，{bars.attrs['source']}", flush=True)
    versions = {pkg: version(pkg) for pkg in ("akshare", "numpy", "pandas", "xgboost")}
    write_json(folder / "manifest.json", dict(end=END, series=meta, pools=POOLS, versions=versions))


def read_manifest(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("end") != END or manifest.get("pools") != POOLS
            or set(manifest.get("series", {})) != {*REFERENCES, *SYMBOLS}):
        raise ValueError("快照范围、名单或行情清单不匹配")
    return manifest


def read_series(folder, symbol, manifest):
    if symbol not in manifest["series"]:
        raise ValueError("不在本次行情清单中")
    path = folder / f"{symbol}.csv"
    meta = manifest["series"][symbol]
    if not path.is_file() or fingerprint(path) != meta["sha256"]:
        raise ValueError(f"{symbol} 快照缺失或内容改变，请恢复原始快照")
    numeric = {name: float for name in ("open", "close", "high", "low", "volume")}
    bars = pd.read_csv(path, parse_dates=["date"], converters=numeric)
    bars.attrs["source"] = meta["source"]
    return bars
