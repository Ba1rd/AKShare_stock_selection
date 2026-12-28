"""可解释因子对照。只在本月前已兑现的执行样本中计算每日 Spearman 相关。"""

import numpy as np
import pandas as pd

from research.rotation.features import FACTORS


def daily_matrix(z, y):
    ranks = pd.DataFrame(np.column_stack((z, y))).rank().to_numpy()
    ranks = ranks - ranks.mean(axis=0)
    lengths = np.sqrt((ranks**2).sum(axis=0))
    scaled = ranks / np.where(lengths > 0, lengths, np.nan)
    return scaled.T @ scaled


def choose(history, names):
    """同日等权。三个子区间用于剔除由单一区间驱动的弱相关。"""
    report = dict(weights={}, details={})
    if not len(history):
        return report
    values = np.asarray(history)
    valid = np.isfinite(values).sum(axis=0)
    mean = np.nansum(values, axis=0) / np.maximum(1, valid)
    choices = []
    for col, name in enumerate(names):
        daily = values[:, col, -1]
        daily = daily[np.isfinite(daily)]
        if len(daily) < 60:
            continue
        segments = [float(a.mean()) for a in np.array_split(daily, 3)]
        avg = float(mean[col, -1])
        consistent = sum(float(seg) * avg > 0 for seg in segments) >= 2
        report["details"][name] = dict(ic=avg, days=len(daily), segments=segments, stable=consistent)
        if consistent:
            choices.append(col)
    kept = []
    for j in sorted(choices, key=lambda i: -abs(mean[i, -1])):
        if all(abs(mean[j, k]) < 0.85 for k in kept):
            kept.append(j)
        if len(kept) == 8:
            break
    if kept:
        weights = np.clip(mean[kept, -1], -0.05, 0.05)
        weights /= np.abs(weights).sum()
        report["weights"] = {names[j]: float(w) for j, w in zip(kept, weights, strict=True)}
    return report


def rolling(x, y, mask, first, cut, cache):
    history = []
    for day in range(max(first, cut - 504), cut):
        row = mask[day]
        if row.sum() < 10:
            continue
        # 延期成交可使早期截面新增样本。以当时已结算的完整掩码判断是否可重用。
        signature = np.packbits(row).tobytes()
        if day not in cache or cache[day][0] != signature:
            z = np.column_stack([x[k][day, row] for k in FACTORS])
            cache[day] = (signature, daily_matrix(z, y[day, row]))
        history.append(cache[day][1])
    return choose(history, FACTORS)


def combine(x, start, stop, eligible, weights, fallback):
    active = eligible[start:stop]
    score = np.zeros(active.shape)
    for name, w in (weights or {fallback: 1.0}).items():
        val = pd.DataFrame(np.where(active, x[name][start:stop], np.nan))
        score += w * val.rank(axis=1, pct=True).to_numpy()
    return score
