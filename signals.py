"""可复算的量价、大盘与宽基 ETF 指标。所有窗口以当前收盘为右端。"""

import numpy as np
import pandas as pd

INDEX = "000300"
ETFS = {
    "510050": "上证50",
    "510300": "沪深300",
    "510500": "中证500",
    "512100": "中证1000",
}
REGIMES = {-1: "偏熊", 0: "震荡", 1: "偏牛"}
VOLUME_LOW, VOLUME_HIGH = 0.7, 1.5
ETF_THRESHOLDS = (0.01, 0.02, 0.01)


def _indexed(frame):
    dates = pd.to_datetime(frame.date.astype(str), format="mixed").dt.normalize()
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("参考行情的日期必须有效、唯一、升序")
    data = frame.set_index(pd.DatetimeIndex(dates, name="date"))[["close", "volume"]].astype(float)
    if not np.isfinite(data).all().all() or (data.close <= 0).any() or (data.volume < 0).any():
        raise ValueError("参考行情的价格或成交量无效")
    return data


def _prior_volume(volume):
    previous = volume.shift().rolling(20).mean()
    return previous.where(previous > 0)


def vote(values: pd.Series, threshold: float) -> pd.Series:
    """小数舍入只用于处理浮点数在阈值边界上的表示误差。"""
    rounded = values.round(12)
    return np.sign(rounded).where(rounded.abs() > threshold, 0).where(values.notna())


def _fund_signals(code, bars, benchmark):
    close = bars.close
    complete = close.rolling(21).count().eq(21)
    ret = close.pct_change(20, fill_method=None).where(complete)
    gap = close / close.rolling(20).mean() - 1
    excess = ret - benchmark
    score = sum(vote(s, t) for s, t in zip((gap, ret, excess), ETF_THRESHOLDS))
    prefix = f"etf_{code}"
    return {
        prefix: score,
        prefix + "_ret20": ret,
        prefix + "_excess20": excess,
        prefix + "_gap": gap,
        prefix + "_volume": bars.volume / _prior_volume(bars.volume),
        prefix + "_drawdown": close / close.rolling(20).max() - 1,
    }


def context_frame(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """在参考品种的日期并集上计算，单个品种断档时不跨缺口补值。"""
    feeds = {code: _indexed(frame) for code, frame in histories.items()}
    calendar = pd.DatetimeIndex(sorted({day for df in feeds.values() for day in df.index}),
                                name="date")
    empty = pd.DataFrame(index=calendar, columns=["close", "volume"], dtype=float)
    close = feeds.get(INDEX, empty).close.reindex(calendar)
    fast, slow = close.rolling(20).mean(), close.rolling(60).mean()
    ret = close.pct_change(20, fill_method=None).where(close.rolling(21).count().eq(21))
    bull = (close > slow) & (fast > slow) & (ret > 0)
    bear = (close < slow) & (fast < slow) & (ret < 0)
    columns = {
        "mkt_close": close, "mkt_ma20": fast, "mkt_ma60": slow,
        "mkt_ret1": close.pct_change(fill_method=None), "mkt_ret20": ret,
        "regime": (bull.astype(float) - bear.astype(float)).where(slow.notna()),
    }
    for code in ETFS:
        columns.update(_fund_signals(code, feeds.get(code, empty).reindex(calendar), ret))
    first, *_, last = ETFS
    columns["style_spread"] = columns[f"etf_{last}_ret20"] - columns[f"etf_{first}_ret20"]
    result = pd.DataFrame(columns, index=calendar)
    result.attrs["sources"] = {code: frame.attrs.get("source") for code, frame in histories.items()}
    return result


def enrich(frame: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.DataFrame:
    """在原股票日历上加列。先构造股票标签，再做精确日期匹配，不删除或复制行。"""
    data = frame.copy()
    close = data.close.astype(float)
    data["ret_5d"] = close.pct_change(5, fill_method=None)
    data["ret_20d"] = close.pct_change(20, fill_method=None)
    if "volume" in data:
        vol = data.volume.astype(float)
        previous = _prior_volume(vol)
        data["vol_previous20"] = previous
        data["vol_ratio20"] = vol / previous
        data["vol_trend"] = vol.rolling(5).mean() / previous
        data["signed_volume"] = np.sign(close.diff()) * (data.vol_ratio20 - 1)
    if context is not None:
        if "date" not in data:
            raise ValueError("关联参考行情需要股票交易日")
        # 逐行匹配股票实际交易日期，停牌时相对收益的起点也要跟随股票。
        aligned = context.reindex(pd.DatetimeIndex(data.date))
        aligned.index = data.index
        data = pd.concat([data, aligned], axis=1)
        data["relative20"] = data.ret_20d - data.mkt_close.pct_change(20, fill_method=None)
        data.attrs.update(context.attrs)
    return data


def volume_state(ratio):
    if pd.isna(ratio):
        return "未知"
    # 与 ETF 投票相同，仅比较边界时消除浮点除法误差，保留原始因子值。
    ratio = round(float(ratio), 12)
    if ratio >= VOLUME_HIGH:
        return "放量"
    return "缩量" if ratio <= VOLUME_LOW else "常量"


def fund_state(score):
    if pd.isna(score):
        return "未知"
    if score >= 2:
        return "偏强"
    return "偏弱" if score <= -2 else "中性"


def describe(frame: pd.DataFrame) -> dict:
    """把最新行转换成可严格 JSON 序列化的证据，缺失与中性分开表示。"""
    row = frame.iloc[-1]
    sources = frame.attrs.get("sources", {})

    def value(name):
        v = row.get(name)
        return float(v) if pd.notna(v) and np.isfinite(v) else None

    ratio = value("vol_ratio20")
    change = value("ret_1d")
    if change is None and len(frame) > 1:
        change = float(row.close / frame.close.iloc[-2] - 1)
    direction = "未知" if change is None else "上涨" if change > 0 else "下跌" if change < 0 else "平盘"
    volume = dict(state=volume_state(ratio), direction=direction, ratio=ratio,
                  previous_mean=value("vol_previous20"), current=value("volume"))
    market = dict(symbol=INDEX, name="沪深300", source=sources.get(INDEX),
                  state=REGIMES.get(value("regime"), "未知"), close=value("mkt_close"),
                  ma20=value("mkt_ma20"), ma60=value("mkt_ma60"), ret20=value("mkt_ret20"),
                  relative20=value("relative20"))
    funds = []
    for code, name in ETFS.items():
        key = f"etf_{code}"
        score = value(key)
        funds.append(dict(symbol=code, name=name, score=score, state=fund_state(score),
                          ret20=value(key + "_ret20"), excess20=value(key + "_excess20"),
                          gap=value(key + "_gap"), drawdown20=value(key + "_drawdown"),
                          volume_ratio=value(key + "_volume"), source=sources.get(code)))
    return dict(volume=volume, market=market, etfs=funds, issues=frame.attrs.get("issues", []))
