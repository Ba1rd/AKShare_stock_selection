"""描述性分层。接力活跃度和投资收益分开，不将结果传给策略。"""

import numpy as np
import pandas as pd

from research.rotation.policy import STATES

VOLUME = ("缩量", "正常", "放量")
FIELDS = ("lianban", "three", "relay", "width")
DRAWS = 2000


def summary(a):
    if not len(a):
        return {"n": 0}
    return dict(n=len(a), **dict(zip(FIELDS, a.mean(axis=0).tolist(), strict=True)))


def stratified(values, state, low):
    groups = {}
    for name in STATES:
        take = state == name
        if min((take & low).sum(), (take & ~low).sum()) >= 10:
            groups[name] = take
    if not groups:
        return None
    total = sum(int(take.sum()) for take in groups.values())
    weights = {k: int(take.sum()) / total for k, take in groups.items()}

    def contrasts(counts):
        result = np.zeros((len(counts), len(FIELDS)))
        valid = np.ones(len(counts), dtype=bool)
        for name, take in groups.items():
            for sign, subset in ((1, take & low), (-1, take & ~low)):
                w = counts[:, subset]
                n = w.sum(axis=1)
                valid &= n > 0
                means = (w @ values[subset]) / np.maximum(n[:, None], 1)
                result += weights[name] * sign * means
        return result[valid]

    n = len(low)
    d = contrasts(np.ones((1, n)))[0]
    output = dict(days=total, weights=weights, diff=dict(zip(FIELDS, d.tolist(), strict=True)))
    for length in (20, 60):
        rng = np.random.default_rng(20261228)
        start = rng.integers(n, size=(DRAWS, (n + length - 1) // length))
        idx = ((start[:, :, None] + np.arange(length)) % n).reshape(DRAWS, -1)[:, :n]
        counts = np.bincount((idx + np.arange(DRAWS)[:, None] * n).ravel(), minlength=n * DRAWS)
        gap = contrasts(counts.reshape(DRAWS, n))
        bounds = None
        if len(gap) >= 1600:
            bounds = dict(zip(FIELDS, np.quantile(gap, [0.025, 0.975], axis=0).T.tolist(), strict=True))
        output[str(length)] = dict(draws=DRAWS, valid=len(gap), ci=bounds)
    return output


def activity(table):
    dates = table.index
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or table.empty
        or not dates.is_monotonic_increasing
        or not dates.is_unique
        or not table.quant_state.isin(STATES).all()
        or not table.persistent.isin(VOLUME).all()
        or not table.relay.isin([False, True]).all()
        or not np.isfinite(table[["lianban", "height", "width"]].to_numpy()).all()
    ):
        raise ValueError("分层日期或指标无效")
    state = table.quant_state.to_numpy()
    volume = table.persistent.to_numpy()
    low = volume == "缩量"
    month = dates.strftime("%Y-%m")
    values = np.column_stack([table.lianban, table.height >= 3, table.relay, table.width]).astype(float)
    return dict(
        days=len(table),
        first=str(dates[0].date()),
        last=str(dates[-1].date()),
        cells={f"{s}/{v}": summary(values[(state == s) & (volume == v)]) for s in STATES for v in VOLUME},
        months={
            str(k): dict(**summary(values[month == k]), low=int(low[month == k].sum()))
            for k in month.unique()
        },
        overall={"缩量": summary(values[low]), "非缩量": summary(values[~low])},
        standardized=stratified(values, state, low),
    )
