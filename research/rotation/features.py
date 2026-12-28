"""信号日收盘前可观测的个股、市场、短线结构和风格因子。"""

import numpy as np
import pandas as pd

from research.regime import macro
from research.rotation.execution import caps
from signals import ETFS

FACTORS = (
    "r1",
    "r5",
    "r20",
    "r60",
    "mom60_5",
    "ma5",
    "ma20",
    "ma60",
    "slope",
    "rel20",
    "overnight",
    "intraday",
    "range",
    "strength",
    "from_high",
    "vol20",
    "downside",
    "vol_ratio",
    "activity",
    "illiquidity",
    "turnover_proxy",
    "streak",
    "boards5",
    "failed5",
    "seal_gap",
)
ENVIRONMENT = (
    "ret60",
    "width",
    "sigma",
    "drawdown",
    "etf_total",
    "style_spread",
    "amount_ratio",
    "amount_5_60",
    "lianban",
    "height",
    "broken_rate",
    "promotion",
)


def ratio(a, b, default=np.nan):
    return np.divide(
        a, b, where=b != 0, out=np.full(np.broadcast_shapes(a.shape, b.shape), default, dtype=float)
    )


def indicators(tape, high, low, volume, ctx):
    if tuple(ctx.index.strftime("%Y-%m-%d")) != tape.dates:
        raise ValueError("参考日历不一致")

    def roll(x, n, method="mean"):
        return getattr(pd.DataFrame(x).rolling(n), method)().to_numpy()

    def lag(x, n):
        return pd.DataFrame(x).shift(n).to_numpy()

    close, pre = tape.close, tape.pre
    daily = ratio(close, pre)
    # 在可观测前收上往前串接，不使用未来分红因子。停牌标记保留。
    price = np.nancumprod(daily, axis=0)
    price[pre <= 0] = np.nan
    ret = daily - 1
    x = {}

    def add(k, a):
        x[k] = np.asarray(a, dtype="f4")

    for n in (1, 5, 20, 60):
        add(f"r{n}", price / lag(price, n) - 1)
    add("mom60_5", lag(price, 5) / lag(price, 60) - 1)
    for n in (5, 20, 60):
        mid = roll(price, n)
        add(f"ma{n}", price / mid - 1)
        if n == 20:
            add("slope", mid / lag(mid, 5) - 1)
    add("rel20", x["r20"] - ctx.mkt_ret20.to_numpy()[:, None])
    add("overnight", ratio(tape.open, pre) - 1)
    add("intraday", ratio(close, tape.open) - 1)
    add("range", ratio(high - low, pre))
    add("strength", ratio(close - low, high - low, 0.5))
    add("from_high", price / roll(price, 60, "max") - 1)
    add("vol20", roll(ret, 20, "std"))
    add("downside", np.sqrt(roll(np.minimum(ret, 0) ** 2, 20)))
    v20 = roll(volume, 20)
    add("vol_ratio", ratio(volume, lag(v20, 1), 0))
    add("activity", ratio(roll(volume, 5), v20, 0))
    amount = close.astype(float) * volume / 100
    average = roll(amount, 20)
    add("adv", average)
    add("turnover_proxy", np.log1p(average))
    add("illiquidity", np.log1p(roll(ratio(abs(ret) * 1e8, amount, 0), 20)))
    floor, cap = caps(tape)
    regular = (high <= cap) & (low >= floor) & (pre > 0)
    available = tape.trading & ~tape.restricted & ~tape.dead & regular
    # 新股初期不作涨停信号。停牌、风险警示和特殊无价格限制日都会断板。
    observable = available & np.isfinite(x["ma60"])
    touched = (high == cap) & observable
    sealed = (close == cap) & touched
    streak = np.zeros_like(pre, dtype="i2")
    streak[0] = sealed[0]
    for i in range(1, len(close)):
        streak[i] = (streak[i - 1] + 1) * sealed[i]
    add("streak", streak)
    add("boards5", roll(sealed, 5, "sum"))
    add("failed5", roll(touched & ~sealed, 5, "sum"))
    add("seal_gap", ratio(close, cap) - 1)
    x.update(sealed=sealed, touched=touched, observable=observable, regular=regular)
    valid = observable & (x["adv"] > 0) & (roll(tape.trading, 60, "sum") >= 40)
    for field in FACTORS:
        valid &= np.isfinite(x[field])
    x["eligible"] = valid
    x["board_tier"] = np.select(
        [sealed, touched, x["boards5"] > 0, (x["r5"] >= 0.05) | (x["r1"] >= 0.04)], [0, 1, 2, 3], default=4
    ).astype("i1")
    votes = (x["ma20"] > 0).astype("i1") + (x["ma60"] > 0) + (x["slope"] > 0) + (x["rel20"] > 0)
    x["trend_tier"] = np.maximum(3 - votes, 0).astype("i1")
    return x


def classify(ratio):
    return pd.Series(
        np.select([ratio.isna(), ratio <= 0.85, ratio >= 1.15], ["未知", "缩量", "放量"], default="正常"),
        index=ratio.index,
    )


def exposure_state(trend, width, etf):
    votes = (trend, width, etf)
    return "偏牛" if votes.count(1) >= 2 else "偏熊" if votes.count(-1) >= 2 else "震荡"


def market_frame(x, ctx, amount):
    active = x["observable"]
    n = active.sum(axis=1)
    width = pd.Series(ratio((active & (x["ma60"] > 0)).sum(axis=1), n), index=ctx.index)
    m = macro(ctx.mkt_close, width)
    m["available"] = n
    m["amount"] = amount
    m["amount_ratio"] = amount / amount.shift().rolling(20).mean()
    m["amount_5_60"] = amount.rolling(5).mean() / amount.shift(5).rolling(60).mean()
    m["persistent"] = classify(m.amount_5_60)
    m["liquidity"] = classify(m.amount_ratio)
    m["limit_up"] = x["sealed"].sum(axis=1)
    m["touched"] = x["touched"].sum(axis=1)
    m["lianban"] = (x["streak"] >= 2).sum(axis=1)
    m["height"] = x["streak"].max(axis=1).astype(int)
    m["broken_rate"] = 1 - m.limit_up / m.touched.replace(0, np.nan)
    m["promotion"] = m.lianban.rolling(5).sum() / m.limit_up.shift().rolling(5).sum().replace(0, np.nan)
    m["active"] = (m.lianban >= 4) & (m.height >= 3) & (m.broken_rate <= 0.35)
    m["sigma"] = ctx.mkt_close.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)
    m["drawdown"] = 1 - ctx.mkt_close / ctx.mkt_close.rolling(60).max()
    m["pressure"] = (m.sigma >= 0.30) | (m.drawdown >= 0.12)
    m["style_spread"] = ctx.style_spread
    for code in ETFS:
        m[code] = ctx[f"etf_{code}"]
    funds = m[list(ETFS)]
    m["etf_total"] = funds.sum(axis=1, min_count=4)
    m["etf_vote"] = ((funds > 0).sum(axis=1) >= 3).astype(int) - ((funds < 0).sum(axis=1) >= 3).astype(int)
    prices = pd.concat([m.index_close - m.ma120, m.ma20 - m.ma60, m.ret60], axis=1)
    m["trend_vote"] = ((prices > 0).sum(axis=1) >= 2).astype(int) - ((prices < 0).sum(axis=1) >= 2).astype(
        int
    )
    m["width_vote"] = (m.width > 0.55).astype(int) - (m.width < 0.45).astype(int)
    m["quant_state"] = [
        exposure_state(*r) for r in zip(m.trend_vote, m.width_vote, m.etf_vote, strict=True)
    ]
    m.loc[
        m[["etf_total", "ma120", "width", "sigma", "drawdown", "style_spread"]].isna().any(axis=1),
        "quant_state",
    ] = "未知"
    m["relay"] = m.active & (m.promotion >= 0.15) & (m.style_spread >= -0.02) & ~m.pressure
    return m
