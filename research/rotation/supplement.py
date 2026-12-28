"""受限时按冻结的数据源映射补齐原始日线。股票池与筛选条件不随接口可达性改变。"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

from research.feeds import AS_OF, checked, exchange_code, normalize_raw, write_table
from research.rotation.universe import FIRST, ROOT, raw, raw_checked, read_pool, verified_listings
from research.rotation.reference import fallback
from research.rotation.universe import price
from study_data import DOCS, fingerprint, write_json, REFERENCES

INPUTS = DOCS / "v6-input-map.csv"
EVENTS = DOCS / "v6-risk-events.csv"


def providers():
    table = pd.read_csv(INPUTS, dtype=str, keep_default_na=False)
    if not table.symbol.equals(read_pool().symbol) or table.provider.value_counts().to_dict() != {
        "BaoStock": 1140,
        "Sohu": 1010,
    }:
        raise ValueError("股票与数据源映射异常")
    return table


ADJUSTED_FALLBACK = ("000982", "600595", "600811")


def split():
    data = providers()
    primary = data.symbol[data.provider == "BaoStock"].tolist()
    adjusted = [s for s in data.symbol if s not in ADJUSTED_FALLBACK]
    return primary, adjusted, frozenset(sorted(primary)[::9])


def capture_sources(out, kind):
    """按事先确定的供应商清单从空目录复跑，不依赖一次批量请求在哪里中断。"""
    out.mkdir(exist_ok=True, parents=True)
    core, adjusted, _ = split()
    if kind == "core":
        raw(out, core)
    elif kind == "adjusted":
        for s in (*REFERENCES, *adjusted):
            cached = (out / "prices" / f"{s}.json").exists()
            price(out, s)
            if not cached:
                time.sleep(0.5)
        if any(not (out / "prices" / f"{s}.json").exists() for s in ADJUSTED_FALLBACK):
            fallback(out, ADJUSTED_FALLBACK)
    else:
        raise ValueError("未知采集模式")


def risk_events():
    data = providers()
    events = {s: [] for s in data.symbol[data.provider == "Sohu"]}
    table = pd.read_csv(EVENTS, dtype={"symbol": str})
    for row in table.itertuples():
        past = events[row.symbol]
        if (
            not FIRST <= row.date <= AS_OF
            or row.isST not in (0, 1)
            or (past and past[-1][0] >= row.date)
            or row.isST == (past[-1][1] if past else 0)
            or not row.source.startswith("https://")
        ):
            raise ValueError(f"{row.symbol} 风险变更记录异常")
        past.append((row.date, row.isST))
    return events


def history(payload, symbol):
    """解析固定结构的 JSONP 数据，不执行脚本。按当时挂牌代码拼接迁移前后。"""
    if not payload.startswith(b"historySearchHandler("):
        raise ValueError("未返回日线")
    data = json.loads(payload[payload.index(b"[") : payload.rindex(b"]") + 1].decode("gbk"))
    if len(data) != 1 or data[0].get("status") != 0 or not data[0].get("hq"):
        raise ValueError("日线为空")
    rows = []
    for item in data[0]["hq"]:
        day, opening, close, change, _, low, high, lots = item[:8]
        if data[0]["code"] != "cn_" + exchange_code(symbol, day):
            raise ValueError("行情代码与日期不符")
        reference = round(float(close) * 100) - round(float(change) * 100)
        if min(float(lots), reference) <= 0:
            raise ValueError("无有效成交量或前收")
        rows.append(
            (day, float(opening), float(high), float(low), float(close), reference / 100, float(lots))
        )
    return rows


def align(rows, adjusted, calendar, events):
    """两源均无交易才能按停牌处理。价格取未复权行情，成交手数取精度更高的一侧。"""
    prices = pd.DataFrame(rows, columns="date open high low close preclose lots".split())
    prices["date"] = pd.to_datetime(prices.date)
    a = prices[prices.date.between(FIRST, AS_OF)].sort_values("date").set_index("date")
    b = adjusted[adjusted.date.between(FIRST, AS_OF)].set_index("date")
    if a.empty or not a.index.is_unique or not a.index.equals(b.index) or not a.index.isin(calendar).all():
        raise ValueError("未复权与复权交易日不一致")
    anchor = None
    if a.index[0] != calendar[0]:
        previous = prices.loc[prices.date < calendar[0]].sort_values("date")
        prior_adj = adjusted.loc[adjusted.date < calendar[0]]
        if (
            previous.empty
            or prior_adj.empty
            or previous.date.iloc[-1] != prior_adj.date.iloc[-1]
            or abs(previous.lots.iloc[-1] - prior_adj.volume.iloc[-1]) > 1.01
        ):
            raise ValueError("首日暂停或缺失，需人工核验前收")
        anchor = previous.close.iloc[-1]
    # 整手展示有舍入误差，极大成交手数的浮点显示精度也有限。
    if not np.allclose(a.lots, b.volume, rtol=2e-7, atol=1.01) or not (b.volume > 0).all():
        raise ValueError("两源成交量不一致")
    a["volume"] = (b.volume * 100).round().astype("int64")
    full = a.reindex(calendar)
    full["tradestatus"] = full.close.notna().astype(int)
    full["volume"] = full.volume.fillna(0).astype("int64")
    start = full.close.ffill()
    if anchor is not None:
        start = start.fillna(anchor)
    for field in ("close", "open", "high", "low", "preclose"):
        full[field] = full[field].fillna(start)
    state = np.zeros(len(calendar), dtype=int)
    for day, value in events:
        state[calendar >= pd.Timestamp(day)] = value
    full["isST"] = state
    return normalize_raw(full.rename_axis("date").reset_index())


def compare(table, reference, risk=True, end=""):
    """核对重合区间全部交易日。停牌日不比较供应商的占位价格。"""
    a = table.set_index("date")
    b = reference.set_index("date")
    if end:
        terminal = b.index == pd.Timestamp(end)
        if b.loc[terminal, "tradestatus"].ne(0).any():
            raise ValueError("摘牌日不应有成交")
        b = b.loc[~terminal]
    if not b.index.isin(a.index).all() or not b.index.is_unique:
        raise ValueError("基线日期异常")
    a = a.loc[b.index]
    if not np.array_equal(a.tradestatus, b.tradestatus):
        raise ValueError("tradestatus 不同")
    live = b.tradestatus == 1
    for key in ("open", "close", "low", "high", "preclose", *(("isST",) if risk else ())):
        mismatch = live & a[key].ne(b[key])
        if mismatch.any():
            raise ValueError(f"{key} 不同 {b.index[mismatch][0].date()}")
    return int(live.sum())


def reconcile(rows, payload):
    """601188 的单日缺口。春节休市前后两端必须一致，复权序列另验日期和成交量。"""
    if payload["code"] != 0:
        raise ValueError("腾讯日线无效")
    index = {r[0]: r for r in rows}
    backfill = {
        r[0]: (r[0], float(r[1]), float(r[3]), float(r[4]), float(r[2]), float(r[5]))
        for r in payload["data"]["sh601188"]["day"]
    }
    prev, day, after = "2025-01-27", "2025-02-05", "2025-02-06"
    for d in (prev, after):
        if index[d][1:5] != backfill[d][1:5]:
            raise ValueError("两侧报价不符")
    row = backfill[day]
    if index[after][5] != row[4]:
        raise ValueError("次日前收不符")
    patch = (*row[:5], index[prev][4], row[5])
    if day in index:
        if index[day][:6] != patch[:6]:
            raise ValueError("修复后行情不符")
        return rows
    return [*rows, patch]


def request(out, s, online):
    paths = [(out / "sohu" / f"{s}.json", exchange_code(s, AS_OF))]
    if paths[0][1] != s:
        paths.append((out / "sohu_before" / f"{s}.json", s))
    rows = []
    for path, symbol in paths:
        if not path.exists() and online:
            time.sleep(0.85)
            response = requests.get(
                "https://q.stock.sohu.com/hisHq",
                params={
                    "code": "cn_" + symbol,
                    "start": "20211001",
                    "end": AS_OF.replace("-", ""),
                    "stat": 1,
                    "order": "D",
                    "period": "d",
                    "callback": "historySearchHandler",
                    "rt": "jsonp",
                },
                timeout=30,
            )
            response.raise_for_status()
            history(response.content, s)
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(response.content)
        rows.extend(history(path.read_bytes(), s))
    if s == "601188":
        path = out / "aux" / "601188.json"
        if not path.exists() and online:
            r = requests.get(
                "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
                params={"param": "sh601188,day,2025-01-27,2025-02-07,10,"},
                timeout=30,
            )
            r.raise_for_status()
            reconcile(rows, r.json())
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(r.content)
        rows = reconcile(rows, json.loads(path.read_bytes()))
        paths.append((path, s))
    return rows, [fingerprint(p) for p, _ in paths]


def build(out, gold=None, online=False):
    from research.rotation.panel import references

    data = providers()
    events = risk_events()
    _, _, overlap = split()
    calendar = references(out)[0].index
    listings = verified_listings(pd.read_csv(out / "basic.csv", dtype=str), data.symbol)
    summary = dict(
        primary=0,
        primary_bars=0,
        original=0,
        original_bars=0,
        filled=0,
        events=fingerprint(EVENTS),
        mapping=fingerprint(INPUTS),
    )
    for i, t in enumerate(data.itertuples()):
        s = t.symbol
        if (t.ipo, t.out) != listings[s]:
            raise ValueError(f"{s} 上市区间与冻结记录不同")
        target = out / "baostock" / f"{s}.csv"
        primary = t.provider == "BaoStock"
        if primary and s not in overlap:
            raw_checked(target)
            continue
        dates = calendar[(calendar >= t.ipo) & (calendar <= (t.out or AS_OF))]
        if t.out:
            dates = dates[dates < t.out]
        try:
            rows, signatures = request(out, s, online)
            volume = checked(out / "prices" / f"{s}.csv")
            table = align(rows, volume, dates, events.get(s, []))
            if primary:
                summary["primary_bars"] += compare(table, raw_checked(target), False, t.out)
                summary["primary"] += 1
                continue
            if gold and i < 200:
                baseline = checked(gold / "raw" / f"{s}.csv")
                summary["original_bars"] += compare(table, baseline)
                summary["original"] += 1
            write_table(
                target,
                table,
                "搜狐证券 + 腾讯证券 + 深交所/公司公告",
                quotes=signatures,
                volume=volume.attrs["sha256"],
                risk=summary["events"],
            )
            summary["filled"] += 1
        except ValueError as exc:
            raise ValueError(f"{s} {exc}") from exc
        if summary["filled"] % 100 == 0:
            print(s, summary["filled"], flush=True)
    write_json(out / "crosscheck.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--gold", type=Path)
    cli.add_argument("--core", action="store_true", help="仅在有可用数据权限时采集映射中的原始 BaoStock 部分")
    cli.add_argument("--online", action="store_true", help="下载缺失的补充日线")
    cli.add_argument("--adjusted", action="store_true", help="按冻结例外清单获取后复权序列")
    args = cli.parse_args()
    if sum([args.core, args.adjusted, args.online]) > 1:
        cli.error("--core、--adjusted 和 --online 只能选择一种")
    if args.core or args.adjusted:
        capture_sources(args.out, "core" if args.core else "adjusted")
    else:
        print(build(args.out, args.gold, args.online))
