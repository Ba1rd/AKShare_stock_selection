"""以历史申赎清单扩展冻结池。供应商响应和研究中间件只写本地。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import socket
import time

import pandas as pd
import requests

from research.feeds import AS_OF, MEMBERS, RAW, _frame, checked, exchange_code, read_universe, write_table
from research.scoring import _one, inputs
from study_data import DOCS, REFERENCES, fingerprint

ROOT = Path("output/v6")
FIRST = "2021-11-01"
TRAIN = "2022-06-01"
ETFS = {"159633": ("000852", 1000), "159532": ("932000", 950)}
URL = "https://api.efunds.com.cn/xcowch/front/etffund/"
POOL = DOCS / "universe-v6.csv"
MARKETS = ("sh000001", "sz399106")


def constituents(fund, rows, n):
    symbols = []
    for row in rows:
        if (
            row["C_FUNDID"] != fund
            or row["BUSI_DATE"] != MEMBERS.replace("-", "")
            or row["D_TRADINGDAY"][:10] != MEMBERS
        ):
            raise ValueError("申赎清单产品或日期不一致")
        code = row["C_STOCKCODE"]
        if code != "159900":
            if not re.fullmatch(r"[036][0-9]{5}", code):
                raise ValueError("未识别的申赎项")
            symbols.append(code)
    if len(rows) != n + 1 or len(symbols) != n or len(set(symbols)) != n:
        raise ValueError("申赎名单缺失、重复或现金项异常")
    return sorted(symbols)


def freeze(baskets):
    parts = [read_universe()[["symbol", "source"]]]
    for code, (index, n) in ETFS.items():
        info, stocks = baskets[code]
        if info["tDate"] != MEMBERS or info["etfInfo"]["C_UNDERLYINGINDEX"].split(".")[0] != index:
            raise ValueError("指数或清单日期异常")
        parts.append(pd.DataFrame({"symbol": constituents(code, stocks, n), "source": code}))
    pool = pd.concat(parts, ignore_index=True)
    if not pool.symbol.is_unique:
        raise ValueError("不同分层存在重合")
    return pool


def basket_cache(folder, online=False):
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(code, method):
        path = folder / (code + "_" + method)
        if not path.exists() and online:
            r = requests.get(
                URL + method, params={"fundCode": code, "tDate": MEMBERS, "listType": 1}, timeout=30
            )
            r.raise_for_status()
            if r.json()["status"] != 1:
                raise ValueError("申赎清单请求失败")
            path.write_bytes(r.content)
        return json.loads(path.read_bytes())["data"]

    return {k: (fetch(k, "baseinfo"), fetch(k, "stocklist")) for k in ETFS}


def read_pool():
    frame = pd.read_csv(POOL, dtype=str)
    if (
        len(frame) != 2150
        or frame.symbol.nunique() != 2150
        or not frame.symbol.str.fullmatch("[036][0-9]{5}").all()
        or not frame.iloc[:200].equals(read_universe()[["symbol", "source"]])
        or not (frame.source.iloc[200:1200] == "159633").all()
        or not (frame.source.iloc[1200:] == "159532").all()
    ):
        raise ValueError("2150 股冻结名单异常")
    return frame


def verified_listings(records, symbols):
    codes = records[records.type.astype(str) == "1"].copy().fillna("")
    codes["symbol"] = codes.code.str[3:]
    lookups = codes.set_index("symbol")
    result = {}
    for s in symbols:
        name = exchange_code(s, AS_OF)
        if name not in lookups.index or not lookups.index.is_unique:
            raise ValueError(f"无法确定 {s} 的上市区间")
        row = lookups.loc[name]
        if not row.ipoDate or row.ipoDate > MEMBERS or (row.outDate and row.outDate <= MEMBERS):
            raise ValueError(f"上市区间异常 {s}")
        result[s] = (row.ipoDate, row.outDate if row.outDate <= AS_OF else "")
    return result


def price(out, s):
    import market

    path = out / "prices" / f"{s}.csv"
    if path.with_suffix(".json").exists():
        checked(path)
        return
    fn = market.fetch_reference if s in REFERENCES else market.fetch_daily
    t = fn(exchange_code(s, AS_OF), end_date=AS_OF.replace("-", ""))
    write_table(path, t, t.attrs["source"])


def raw_checked(path):
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if fingerprint(path) != meta["sha256"]:
        raise ValueError("未复权缓存校验失败")
    d = pd.read_csv(path, parse_dates=["date"])
    if len(d) != meta["rows"] or set(d) != set(RAW.split(",")):
        raise ValueError("未复权缓存字段不符")
    missing = d.volume.isna()
    if (missing & d.tradestatus.ne(0)).any():
        raise ValueError("非停牌日不可填充成交量")
    d.loc[missing, "volume"] = 0
    d.attrs.update(meta)
    return d


def raw(out, symbols):
    import baostock as bs

    socket.setdefaulttimeout(20)
    if bs.login().error_code != "0":
        raise RuntimeError("BaoStock 登录失败")
    try:
        if not (out / "basic.csv").exists():
            basic = _frame(bs.query_stock_basic())
            verified_listings(basic, symbols)
            basic.to_csv(out / "basic.csv", index=False, lineterminator="\n")
        for s in symbols:
            target = out / "baostock" / (s + ".csv")
            if target.with_suffix(".json").exists():
                raw_checked(target)
                continue
            code = ("sh." if s[0] == "6" else "sz.") + exchange_code(s, AS_OF)
            for i in range(3):
                try:
                    table = _frame(
                        bs.query_history_k_data_plus(
                            code, RAW, start_date=FIRST, end_date=AS_OF, frequency="d", adjustflag="3"
                        )
                    )
                    break
                except (RuntimeError, OSError):
                    if i == 2:
                        raise
                    time.sleep(3 + i)
                    if bs.login().error_code != "0":
                        raise RuntimeError("BaoStock 重新登录失败")
            write_table(target, table, "BaoStock")
            print("raw", s, len(table), flush=True)
            time.sleep(0.12)
    finally:
        bs.logout()


def capture(out, kind, workers=2):
    out.mkdir(exist_ok=True, parents=True)
    syms = read_pool().symbol.tolist()
    if kind == "verify":
        if not freeze(basket_cache(out / "pcf", True)).equals(read_pool()):
            raise ValueError("供应商历史清单与冻结股票池不一致")
    elif kind == "raw":
        raw(out, syms)
    elif kind == "amounts":
        import akshare as ak

        for code in MARKETS:
            path = out / "amounts" / (code + ".csv")
            if not path.with_suffix(".json").is_file():
                d = ak.stock_zh_index_daily_tx(
                    symbol=code, start_date=FIRST.replace("-", ""), end_date=AS_OF.replace("-", "")
                )
                write_table(path, d, "腾讯证券")
            checked(path)
    elif kind == "prices":
        with ThreadPoolExecutor(max_workers=min(workers, 2)) as executor:
            for _ in executor.map(price, [out] * (len(syms) + len(REFERENCES)), [*REFERENCES, *syms]):
                pass
    elif kind == "scores":
        ctx, refs = inputs(out)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_one, out, s, ctx, refs) for s in syms]
            for i, job in enumerate(as_completed(futures), 1):
                print(i, *job.result(), flush=True)
    else:
        raise ValueError("未知采集步骤")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("kind", choices=["verify", "raw", "amounts", "prices", "scores"])
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=2, choices=range(1, 17))
    args = cli.parse_args()
    capture(args.out, args.kind, args.workers)
