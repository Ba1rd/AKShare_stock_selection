"""固定日线级别的可复核近似。记录获知日，任何后续端点替换均不回填。"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .breadth import TECH
from .feeds import BEGIN, DEFAULT_DIR, REFERENCES, checked, write_table
from study_data import write_json


@dataclass(frozen=True)
class Candle:
    day: str
    high: float
    low: float
    high_day: str = ""
    low_day: str = ""


@dataclass(frozen=True)
class Point:
    bar: int
    day: str
    known: str
    kind: int
    price: float


def absorb(a, b, direction):
    """存在包含关系时向上取高高、向下取低低。并列保留较早日期。"""
    if (a.high - b.high) * (a.low - b.low) > 0:
        return None
    hi = a if (a.high - b.high) * direction >= 0 else b
    lo = a if (a.low - b.low) * direction >= 0 else b
    return Candle(b.day, hi.high, lo.low, hi.high_day or hi.day, lo.low_day or lo.day)


def accept(points, candidate):
    if not points:
        points.append(candidate)
        return True
    last = points[-1]
    if (candidate.price - last.price) * candidate.kind <= 0:
        return False
    if last.kind == candidate.kind:
        points[-1] = candidate
    elif candidate.bar - last.bar >= 4:
        points.append(candidate)
    else:
        return False
    return True


def center(values):
    if len(values) < 4:
        return None
    lines = list(zip(values[-4:-1], values[-3:]))
    lower, upper = max(map(min, lines)), min(map(max, lines))
    return (lower, upper) if lower < upper else None


def impulse(points):
    a, b, c, d, e, f = points
    return a < c < b < e < d < f and d - c >= min(b - a, f - e)


def wave(values, close):
    for sign, side, name in [(1, "向上", "上行"), (-1, "向下", "下行")]:
        v = [sign * y for y in values[-9:]]
        price = sign * close
        if len(v) == 9 and impulse(v[:6]):
            a, b, c = v[-3:]
            if v[0] < c < a < b < v[5] and c <= price <= v[5]:
                return name + "五浪后ABC候选"
        if len(v) >= 6 and impulse(v[-6:]) and v[-6] <= price <= v[-1]:
            return side + "五浪候选"
    return "未确认"


def fractal(bars):
    if len(bars) < 3:
        return None
    a, b, c = bars[-3:]
    if b.high > max(a.high, c.high) and b.low > max(a.low, c.low):
        return Point(len(bars) - 2, b.high_day or b.day, c.day, 1, b.high)
    if b.low < min(a.low, c.low) and b.high < min(a.high, c.high):
        return Point(len(bars) - 2, b.low_day or b.day, c.day, -1, b.low)
    return None


def scan(df):
    if (
        not df.index.is_monotonic_increasing
        or df.empty
        or not df.index.is_unique
        or not np.isfinite(df[["high", "low", "close"]]).all().all()
        or not df.close.between(df.low, df.high).all()
    ):
        raise ValueError("K 线无效或乱序")
    bars, points, states = [], [], []
    direction = 0
    path = ""
    candidate = "未确认"
    for row in df.itertuples():
        day = str(row.Index.date())
        current = Candle(day, row.high, row.low)
        merged = absorb(bars[-1], current, direction) if direction else None
        if merged is not None:
            bars[-1] = merged
        elif bars and not direction and absorb(bars[-1], current, 1):
            # 起始包含还没有已知方向，仅保留最新一根作为起点。
            bars[-1] = current
        else:
            if bars:
                direction = 1 if current.high > bars[-1].high else -1
            bars.append(current)
            turn = fractal(bars)
            if turn and accept(points, turn):
                path = "|".join(f"{p.day}/{p.known}/{p.price:g}" for p in points[-9:])
        values = [p.price for p in points[-9:]]
        if points and points[-1].known == day:
            candidate = wave(values, row.close)
        elif candidate != "未确认" and wave(values, row.close) != candidate:
            candidate = "未确认"
        zone = center(values)
        chan = "无三笔重叠"
        if zone:
            chan = "中枢上方" if row.close > zone[1] else "中枢下方" if row.close < zone[0] else "中枢内"
        states.append(
            dict(
                pivots=len(points),
                pivot=points[-1].day if points else "",
                known=points[-1].known if points else "",
                direction=("顶" if points[-1].kind > 0 else "底") if points else "未确认",
                low_center=zone[0] if zone else np.nan,
                high_center=zone[1] if zone else np.nan,
                chan=chan,
                elliott=candidate,
                path=path,
            )
        )
    return pd.DataFrame(states, index=df.index)


def summarize(frame, price):
    future = (price.shift(-20) / price - 1).reindex(frame.index)
    result = {"latest": json.loads(frame.iloc[-1].to_json(force_ascii=False))}
    for field in ("chan", "elliott"):
        groups = {}
        for key, data in frame.groupby(field):
            r = future.loc[data.index].dropna()
            groups[key] = dict(
                days=len(data),
                n20=len(r),
                avg20=float(r.mean()) if len(r) else None,
                positive20=float((r > 0).mean()) if len(r) else None,
            )
        result[field] = groups
    return result


def generate(out):
    summaries = {}
    for code in (*REFERENCES, *TECH):
        path = out / ("tech" if code in TECH else "prices") / f"{code}.csv"
        bars = checked(path).set_index("date")
        frame = scan(bars).loc[BEGIN:]
        summary = summarize(frame, bars.close)
        print(code, summary["latest"]["chan"], summary["latest"]["elliott"])
        write_table(out / "structure" / f"{code}.csv", frame.reset_index(), "分型、笔、三笔重叠和波浪候选")
        summaries[code] = summary
    write_json(out / "structure.json", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    generate(parser.parse_args().out)
