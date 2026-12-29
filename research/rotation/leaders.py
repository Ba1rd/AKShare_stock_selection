"""收盘和午间的行业与连板展示。当前行业分类不得用于历史信号、选股或回测。

新浪财经行情中心下的申万一级行业，取 Market_Center.getHQNodes 的 sw1_ 节点，
按代码逐页取 getHQNodeData，与 getHQNodeStockCount 逐一核对后仅保留冻结池。
按挂牌代码匹配 BaoStock basic.csv 的简称，行业日期为采集日，已摘牌的行业留空。
"""

from datetime import datetime

import numpy as np
import pandas as pd

from research.broker import limits
from research.feeds import AS_OF, exchange_code
from research.rotation.opening import fen, next_day, read_rows
from study_data import DOCS

INDUSTRIES = DOCS / "v7-industries.csv"


def _directory():
    data = pd.read_csv(INDUSTRIES, dtype=str).set_index("symbol")
    if not data.index.is_unique or data["name"].isna().any() or not data.date.eq("2026-12-29").all():
        raise ValueError("行业快照日期或股票简称无效")
    return data


def names():
    return _directory()["name"].to_dict()


def _summary(tape, day, observable, r1, r5, r20, streak):
    data = _directory().loc[list(tape.symbols)].copy()
    coverage = int(data.industry.count())
    data["code"] = [exchange_code(s, day) for s in tape.symbols]
    data["r1"], data["r5"], data["r20"], data["streak"] = r1, r5, r20, streak
    data = data.loc[observable].copy()
    if data.industry.isna().any() or not np.isfinite(data[["r1", "r5", "r20", "streak"]]).all().all():
        raise ValueError("观察样本缺少行业或收益数据")
    data["streak"] = data.streak.astype(int)
    # 平盘股收益连乘后可能残留 1e-16 量级的尾差。
    data["up"] = data.r5 > 1e-12
    data = data.sort_values(["r5", "code"], ascending=[False, True])
    high = data[data.streak >= 2].sort_values("streak", ascending=False, kind="stable")
    sectors = (
        data.groupby("industry")
        .agg(
            r5=("r5", "mean"),
            r20=("r20", "mean"),
            breadth=("up", "mean"),
            count=("code", "size"),
            leader=("name", "first"),
        )
        .rename_axis("name")
        .reset_index()
    )
    sectors = sectors[sectors["count"] >= 5].copy()
    sectors["score"] = (
        40 * sectors.r5.rank(pct=True) + 35 * sectors.r20.rank(pct=True) + 25 * sectors.breadth
    )
    sectors = sectors.sort_values(["score", "name"], ascending=[False, True])
    return dict(
        sectors=sectors.to_dict("records"),
        leaders=high[["code", "name", "industry", "streak", "r1", "r5"]].to_dict("records"),
        coverage=coverage,
        source="新浪财经申万一级行业（2026-12-29 采集），简称取自 BaoStock 冻结名录。仅作截面展示。",
    )


def build(tape, x, i):
    """只展示已冻结面板末日的行情，返回已匹配行业的池内股票数。"""
    if i not in (-1, len(tape.dates) - 1) or tape.dates[-1] != AS_OF:
        raise ValueError("当前行业快照仅支持冻结面板最后一个交易日")
    return _summary(tape, AS_OF, x["observable"][i], x["r1"][i], x["r5"][i], x["r20"][i], x["streak"][i])


def intraday(tape, x, quotes_path):
    """用午间价格接续前 4 / 19 日实际收益，已触及涨停但卖盘未清空时不计暂封。"""
    if tape.dates[-1] != AS_OF or len(tape.dates) < 19:
        raise ValueError("午间预览需要冻结面板末日及前 19 日收益")
    day = next_day(tape)
    index = {s: j for j, s in enumerate(tape.symbols)}
    seen = set()
    change = np.full(len(index), np.nan)
    streak = np.zeros(len(index), dtype=int)
    for row in read_rows(quotes_path):
        s = row["symbol"]
        if row["kind"] != "stock" or s not in index:
            continue
        if s in seen or row["code"] != exchange_code(s, day):
            raise ValueError(f"午间行情重复或挂牌代码错误 {s}")
        seen.add(s)
        stamp = datetime.strptime(row["qq_time"], "%Y-%m-%d %H:%M:%S").isoformat(" ")
        if row["quote_time"] != day + " 11:30:00" or not day + " 11:30:00" <= stamp < day + " 13:00:00":
            raise ValueError(f"午间行情时间异常 {s}")
        j = index[s]
        if row["isST"] == "1" or not x["observable"][-1, j]:
            continue
        prev, last = fen(row["prev"]), fen(row["last"])
        if (
            row["isST"] != "0"
            or row["status"] != "00"
            or int(row["volume"]) <= 0
            or prev != tape.close[-1, j]
            or prev != fen(row["qq_prev"])
            or last != fen(row["qq_last"])
        ):
            raise ValueError(f"午间行情双源价格或交易状态异常 {s}")
        low, high = limits(s, prev / 100, day)
        cap = fen(high)
        if cap != fen(row["qq_limit_up"]) or not fen(low) <= last <= cap:
            raise ValueError(f"午间行情涨跌停价异常 {s}")
        change[j] = last / prev
        if last == cap == fen(row["bid"]) and int(row["bid_size"]) > 0 and int(row["ask_size"]) == 0:
            streak[j] = int(x["streak"][-1, j]) + 1

    # 此次午间报价覆盖前收全部可观察股票，缺报会改变行业宽度和排名。
    if any(s not in seen for s, j in index.items() if x["observable"][-1, j]):
        raise ValueError("午间行情缺少前收可观察股票")
    active = np.isfinite(change)
    if not active.any():
        raise ValueError("午间行情没有有效样本")
    # 收益使用各日真实参考前收，避免跨除权日直接比较未复权价格。
    history = tape.close[-19:, active] / tape.pre[-19:, active]

    def trailing(n):
        result = np.full_like(change, np.nan)
        result[active] = history[-(n - 1) :].prod(axis=0) * change[active] - 1
        return result

    summary = _summary(tape, day, active, change - 1, trailing(5), trailing(20), streak)
    return dict(
        date=day,
        time="11:30:00",
        count=int(active.sum()),
        leaders=summary["leaders"],
        sectors=summary["sectors"],
        note="新浪午间报价与腾讯核对。暂封要求涨停价有买单、卖一量为零，收盘前可能打开。",
    )
