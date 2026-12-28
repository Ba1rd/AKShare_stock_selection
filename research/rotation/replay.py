"""独立复核净收益标签。用 v5 的 Decimal 费率、整手算法和逐日循环复算。"""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from research.broker import Fees, charges, limits, size_order
from research.rotation.execution import HORIZONS
from research.rotation.panel import read_panel
from research.rotation.universe import ROOT
from study_data import write_json

SEED = 20261228
SAMPLE = 50000
EXTRA = 1000


def one(tape, i, j, h):
    """只从买入日开始向后读取。除权衔接用分数保存精确比例。"""
    k = i + 1
    symbol = tape.symbols[j]
    missing = (-1, np.nan)
    if k >= len(tape.dates) or tape.dead[k, j] or not tape.trading[k, j] or tape.restricted[k, j]:
        return missing
    low, cap = limits(symbol, int(tape.pre[k, j]) / 100, tape.dates[k], bool(tape.st[k, j]))
    price = int(tape.open[k, j])
    if not round(low * 100) <= price < round(cap * 100):
        return missing
    shares = size_order(symbol, (100_000_000 // (3 * h)) / 100, cap, Fees())
    if not shares:
        return missing
    buy = shares * price
    debit = buy + round(sum(charges(buy / 100, False, Fees()).values()) * 100)
    held = Fraction(shares)
    for q in range(k + 1, len(tape.dates)):
        if tape.dead[q, j]:
            return q, -1.0
        if tape.close[q - 1, j] != tape.pre[q, j]:
            held *= Fraction(int(tape.close[q - 1, j]), int(tape.pre[q, j]))
        if q < i + h or not tape.trading[q, j]:
            continue
        day = tape.dates[q]
        low, cap = limits(symbol, int(tape.pre[q, j]) / 100, day, bool(tape.st[q, j]))
        px = int(tape.close[q, j])
        if not tape.retirement[0][q, j] and not round(low * 100) < px <= round(cap * 100):
            continue
        value = int(held * px + Fraction(1, 2))
        fees = Fees(stamp=0.001 if day < "2023-08-28" else 0.0005)
        credit = value - round(sum(charges(value / 100, True, fees).values()) * 100)
        return q, credit / debit - 1.0
    return missing


def check_targets(tape, y, end, h, seed=SEED, n=SAMPLE):
    """全量时间边界 + 随机样本、延期退出和核销的分层复核。"""
    active = np.isfinite(y)
    day = np.arange(len(tape.dates))[:, None]
    if (
        y.shape != tape.close.shape
        or end.shape != y.shape
        or not np.array_equal(active, end >= 0)
        or np.any(end < -1)
        or np.any(end >= len(day))
        or np.isinf(y).any()
        or (active & (end <= day + 1)).any()
    ):
        raise ValueError("标签退出日期或收益与 T+1 要求冲突")
    rows, cols = np.nonzero(active)
    exitday = end[rows, cols]
    death = tape.dead[exitday, cols]
    delayed = exitday > rows + h
    if np.any((exitday < rows + h) & ~death) or np.any(y[rows[death], cols[death]] != -1):
        raise ValueError("标签退出日早于到期或未按零回收核销")
    rng = np.random.default_rng(seed + h)
    ids = set(rng.choice(y.size, size=min(n, y.size), replace=False).tolist())
    for mask in (delayed, death):
        subset = np.flatnonzero(mask)
        sub = rng.choice(subset, size=min(EXTRA, len(subset)), replace=False)
        ids.update((rows[sub] * y.shape[1] + cols[sub]).tolist())
    for index in sorted(ids):
        i, j = divmod(index, y.shape[1])
        q, net = one(tape, i, j, h)
        if q != end[i, j] or (q >= 0 and abs(y[i, j] - net) > 1e-12):
            raise ValueError(f"{tape.symbols[j]} {tape.dates[i]} H={h} 不符 {q}/{end[i,j]} {net}/{y[i,j]}")
    return dict(
        checked=len(ids),
        settled=len(rows),
        delayed=int(delayed.sum()),
        writeoff=int(death.sum()),
        unfilled_or_open=int(y.size - len(rows)),
    )


def replay(out):
    tape, _, _, targets, panel = read_panel(out, targets=True)
    report = dict(
        panel=panel,
        days=len(tape.dates),
        symbols=len(tape.symbols),
        traded=int(tape.trading.sum()),
        risk_traded=int((tape.st & tape.trading).sum()),
        delisted=int(tape.dead[-1].sum()),
        seed=SEED,
        n=SAMPLE,
        additional=EXTRA,
        crosscheck=json.loads((out / "crosscheck.json").read_bytes()),
        tests={},
    )
    for h in HORIZONS:
        report["tests"][str(h)] = check_targets(tape, targets[f"ret{h}"], targets[f"exit{h}"], h)
        print(h, report["tests"][str(h)], flush=True)
    write_json(out / "audit.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT)
    replay(parser.parse_args().out)
