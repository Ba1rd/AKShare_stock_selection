"""沪深 300 与国际市场收益率的联动、宏观年度历史版本。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .feeds import BEGIN, DEFAULT_DIR, checked, write_table
from .world_data import world
from study_data import INDEX, write_json


def aligned(cn, foreign):
    for series in (cn, foreign):
        if not (
            series.index.is_monotonic_increasing
            and series.index.is_unique
            and series.gt(0).all()
            and np.isfinite(series).all()
        ):
            raise ValueError("收盘序列需正值、升序且日期唯一")
    # 海外收盘保守地到次日北京时间 06:00 才可见。以 09:30 为 A 股观测点。
    dates = cn.index
    quotes = pd.DataFrame({"close": foreign, "source": foreign.index})
    quotes.index = quotes.index + pd.Timedelta(days=1, hours=6)
    visible = quotes.reindex(dates + pd.Timedelta(hours=9, minutes=30), method="ffill")
    visible.index = dates
    changed = visible.source.ne(visible.source.shift())
    return pd.DataFrame(
        {
            "cn": cn.pct_change(fill_method=None),
            "same": foreign.pct_change(fill_method=None).reindex(dates),
            "known": visible.close.pct_change(fill_method=None).where(changed),
            "through": visible.source.where(changed),
        }
    )


def rolling(frame, col, n):
    matched = frame[["cn", col]].dropna()
    return matched.cn.rolling(n).corr(matched[col]).reindex(frame.index)


def stats(frame, col, n=None):
    data = frame[["cn", col]].dropna()
    if n:
        data = data.tail(n)
    info = dict(
        n=len(data),
        first=str(data.index[0].date()) if len(data) else None,
        last=str(data.index[-1].date()) if len(data) else None,
        pearson=None,
        spearman=None,
        same_sign=None,
    )
    if len(data) >= (n or 30) and data.nunique().min() > 1:
        info.update(
            pearson=round(float(data.cn.corr(data[col])), 7),
            spearman=round(float(data.cn.rank().corr(data[col].rank())), 7),
            same_sign=round(float((np.sign(data.cn) == np.sign(data[col])).mean()), 7),
        )
    return info


def phase_asof(dates, vintages):
    ready = vintages.set_index("available_from").sort_index()
    result = ready.reindex(dates, method="ffill")
    result["phase"] = [
        "未知"
        if pd.isna(g) or pd.isna(d)
        else ("增长偏强" if g > 0 else "增长偏弱" if g < 0 else "增长持平")
        + "·"
        + ("通胀偏高" if d > 0 else "通胀偏低" if d < 0 else "通胀持平")
        for g, d in zip(result.gdp_10m30, result.deflator_10m30)
    ]
    return result


def generate(out, cache, online=False):
    cn = checked(out / "prices" / f"{INDEX}.csv").set_index("date").close
    series, vintages = world(cache, online)
    summary = {}
    curves = []
    for key, foreign in series.items():
        frame = aligned(cn, foreign)
        summary[key] = {}
        for col in ("same", "known"):
            summary[key][col] = {
                "all": stats(frame.loc[BEGIN:], col),
                "long": stats(frame, col),
                **{str(n): stats(frame, col, n) for n in (60, 120, 252)},
                **{str(year): stats(frame.loc[str(year)], col) for year in (2024, 2025, 2026)},
            }
            for n in (60, 120, 252):
                frame[f"{col}_{n}"] = rolling(frame, col, n)
        print(key, [(i["all"]["n"], i["all"]["pearson"]) for i in summary[key].values()])
        curves.append(frame.add_prefix(key + "_"))
    daily = pd.concat(curves, axis=1).loc[BEGIN:]
    write_table(out / "correlations.csv", daily.reset_index(), "跨市场收盘收益")
    phase = phase_asof(cn.index, vintages)
    write_table(out / "phase.csv", phase.reset_index(), "世界银行 WDI Archives")
    latest = dict(vintages.iloc[-1].to_dict())
    latest["available_from"] = str(latest["available_from"].date())
    latest["phase"] = phase.iloc[-1].phase
    latest["vintages"] = len(vintages)
    print(latest)
    write_json(out / "international.json", dict(correlation=summary, wave=latest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    generate(args.out, args.cache or args.out / "world", args.online)
