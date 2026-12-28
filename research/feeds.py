"""固定名单、后复权训练行情和未复权成交行情。下载可断点续传。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import socket
import time

import numpy as np
import pandas as pd

from study_data import DOCS, SYMBOLS, REFERENCES, fingerprint, write_json

AS_OF = "2026-12-28"
BEGIN = "2024-01-02"
MEMBERS = "2023-12-29"
DEFAULT_DIR = Path("output/v5")
UNIVERSE = DOCS / "universe-v5.csv"
RAW = "date,open,high,low,close,preclose,volume,tradestatus,isST"


def build_universe(hs300, zz500, preserve=SYMBOLS):
    first, second, prior = map(set, (hs300, zz500, preserve))
    if (len(first) != 300 or len(second) != 500 or first & second or prior - first - second
            or any(not re.fullmatch(r"[036][0-9]{5}", s) for s in first | second)):
        raise ValueError("指数名单重复、缺失或与 v4 股票池不符")
    rows = []
    for members, name, n in [(first, "hs300", 75), (second, "zz500", 125)]:
        required = prior & members
        if len(required) > n:
            raise ValueError("保留数超过分层配额")
        others = sorted(members - required, key=lambda s: sha256(("aks-v5/" + s).encode()).digest())
        for code in sorted(required | set(others[:n - len(required)])):
            rows.append((code, name, int(code in prior)))
    return pd.DataFrame(rows, columns=["symbol", "source", "v4"])


def read_universe():
    table = pd.read_csv(UNIVERSE, dtype={"symbol": str})
    if (table.symbol.nunique() != 200 or len(table) != 200
            or not table.symbol.str.fullmatch(r"[036][0-9]{5}").all()
            or table.source.value_counts().to_dict() != {"hs300": 75, "zz500": 125}
            or set(table[table.v4 == 1].symbol) != set(SYMBOLS)):
        raise ValueError("200 股冻结名单不完整")
    return table


def _frame(result):
    # 逐行读取，避开旧客户端批量接口在 pandas 2+ 中使用的 DataFrame.append。
    items = []
    while result.error_code == "0" and result.next():
        items.append(result.get_row_data())
    if result.error_code != "0" or not items:
        raise RuntimeError(f"BaoStock 查询失败 {result.error_code}")
    return pd.DataFrame(items, columns=result.fields)


def verify_members(bs):
    def codes(fn):
        rows = _frame(fn(MEMBERS))
        if (rows.updateDate > MEMBERS).any():
            raise ValueError("指数成分晚于研究起点")
        return rows.code.str[3:]
    actual = build_universe(codes(bs.query_hs300_stocks), codes(bs.query_zz500_stocks))
    if not actual.equals(read_universe()):
        raise ValueError("指数成分或排序规则发生变化，请核对已发布名单")


def normalize_raw(frame):
    df = frame[RAW.split(",")].copy()
    df["date"] = pd.to_datetime(df.date)
    if (df.empty or df.date.isna().any() or not df.date.is_monotonic_increasing
            or df.date.duplicated().any() or df.date.max() > pd.Timestamp(AS_OF)):
        raise ValueError("成交日期异常")
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col])
    if (not np.isfinite(df.iloc[:, 1:].to_numpy(dtype=float)).all()
            or not df[["tradestatus", "isST"]].isin([0, 1]).all().all()
            or (df.volume < 0).any() or (df[["preclose", "low"]] <= 0).any().any()
            or (df.low > df[["open", "close"]].min(axis=1)).any()
            or (df.high < df[["open", "close"]].max(axis=1)).any()):
        raise ValueError("成交字段无效")
    return df


def exchange_code(symbol, day):
    """保持 2023 年名单标识不变，交易流水按当日挂牌代码显示。"""
    if symbol == "300114" and day >= "2025-02-17":
        return "302132"
    return symbol


def retry_feed(fn, attempts=3, pause=1):
    for i in range(attempts):
        try:
            return fn()
        except (RuntimeError, OSError):
            if i == attempts - 1:
                raise
            time.sleep(pause * (i + 1))


def align_tape(prices, flags):
    a, b = prices.copy(), flags.copy()
    a["date"] = pd.to_datetime(a.date)
    b["date"] = pd.to_datetime(b.date)
    for col in ["preclose", "isST", "tradestatus"]:
        b[col] = pd.to_numeric(b[col])
    prices_only = a[["date", "open", "high", "low", "close", "volume"]]
    table = b.merge(prices_only, on="date", how="outer", validate="one_to_one")
    table["volume"] = (table.volume * 100).round()
    paused = table.tradestatus.eq(0)
    if (paused & table.volume.gt(0)).any():
        raise ValueError("交易状态与实际成交量冲突")
    for col in ["open", "high", "low", "close"]:
        table.loc[paused, col] = table.loc[paused, "preclose"]
    table.loc[paused, "volume"] = 0
    return normalize_raw(table)


def raw_daily(symbol, bs, prices=None):
    code = ("sh." if symbol.startswith("6") else "sz.") + symbol
    fields = RAW if prices is None else "date,preclose,tradestatus,isST"
    result = bs.query_history_k_data_plus(code, fields, start_date="2023-12-29",
                                          end_date=AS_OF, frequency="d", adjustflag="3")
    data = _frame(result)
    return normalize_raw(data) if prices is None else align_tape(prices, data)


def fetch_stock(symbol):
    import market
    fetch = market.fetch_reference if symbol in REFERENCES else market.fetch_daily
    data = fetch(exchange_code(symbol, AS_OF), end_date=AS_OF.replace("-", ""))
    if data.date.iloc[-1] != pd.Timestamp(AS_OF):
        raise ValueError(f"{symbol} 行情末日与截止日不符，请核对停牌或退市")
    return data


def write_table(path, df, source, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = path.with_suffix(".part")
    df.to_csv(buf, index=False, lineterminator="\n")
    buf.replace(path)
    write_json(path.with_suffix(".json"), dict(source=source, sha256=fingerprint(path),
                                              rows=len(df), **meta))


def checked(path):
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if fingerprint(path) != meta["sha256"]:
        raise ValueError(f"{path.name} 文件校验失败")
    cols = ("open", "high", "low", "close", "volume", "preclose", "legacy", "market@35", "full@35")
    frame = pd.read_csv(path, parse_dates=["date"], converters=dict.fromkeys(cols, float),
                        dtype={"symbol": str})
    if len(frame) != meta["rows"]:
        raise ValueError("记录数不匹配")
    frame.attrs.update(meta)
    return frame


def _fetch_one(folder, symbol, bs=None):
    path = folder / (symbol + ".csv")
    if path.with_suffix(".json").exists():
        checked(path)
        return
    if bs is None:
        data = fetch_stock(symbol)
        source = data.attrs["source"]
    else:
        import market
        code = exchange_code(symbol, AS_OF)
        prices = market.fetch_daily(code, start_date="20231229",
                                    end_date=AS_OF.replace("-", ""), adjust="")
        def query():
            try:
                return raw_daily(code, bs, prices)
            except RuntimeError:
                # 连接超时后重新登录，避免对下一个请求读取上一个的残留响应。
                bs.login()
                raise
        data = retry_feed(query)
        source = prices.attrs["source"] + " + BaoStock"
        if data.date.iloc[-1] != pd.Timestamp(AS_OF) or data.date.iloc[0] > pd.Timestamp(BEGIN):
            raise ValueError(f"{symbol} 成交日范围异常，核对上市、退市或缺数")
    write_table(path, data, source)
    print(symbol, source, len(data), flush=True)


def capture(out, kind, workers):
    symbols = read_universe().symbol.tolist()
    bad = []
    if kind == "prices":
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {s: pool.submit(_fetch_one, out / kind, s) for s in (*REFERENCES, *symbols)}
            for s, job in jobs.items():
                try:
                    job.result()
                except (ValueError, RuntimeError) as exc:
                    print(s, type(exc).__name__, str(exc), flush=True)
                    bad.append(s)
    else:
        import baostock as bs
        socket.setdefaulttimeout(15)
        if bs.login().error_code != "0":
            raise RuntimeError("BaoStock 连接失败")
        try:
            if kind == "verify":
                verify_members(bs)
                return
            for s in symbols:
                try:
                    _fetch_one(out / kind, s, bs)
                except (RuntimeError, ValueError) as exc:
                    print(s, str(exc), flush=True)
                    bad.append(s)
        finally:
            bs.logout()
    if bad:
        raise RuntimeError(f"未完成的证券 {bad}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="冻结实验所用的行情，复用已校验的文件")
    parser.add_argument("kind", choices=["verify", "prices", "raw"])
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--workers", type=int, default=2, choices=[1, 2, 3])
    args = parser.parse_args()
    capture(args.out, args.kind, args.workers)
