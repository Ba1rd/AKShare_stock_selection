"""A 股收盘日线。真实行情与离线演示使用独立入口，成交量统一为手。"""

import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import akshare as ak
import numpy as np
import pandas as pd

from signals import ETFS, INDEX, context_frame

# AKShare 1.20.39 通过全局配置为各次 HTTP 请求设置连接与读取超时。
ak.set_timeout((3, 6))

_EXCHANGES = {
    "sh": ("600", "601", "603", "605", "688", "689"),
    "sz": ("000", "001", "002", "003", "300", "301", "302"),
    "bj": ("43", "44", "83", "87", "88", "92"),
}
# 20 行预热、20 个已知标签和最新待预测的一行。
_MIN_HISTORY = 41
SUPPORTED_PREFIXES = tuple(p for prefixes in _EXCHANGES.values() for p in prefixes)
_COLUMNS = ["date", "open", "close", "high", "low", "volume"]


def _exchange(symbol: str) -> str:
    if isinstance(symbol, str) and re.fullmatch(r"[0-9]{6}", symbol):
        for exchange, prefixes in _EXCHANGES.items():
            if symbol.startswith(prefixes):
                return exchange
    raise ValueError("请输入六位沪深京 A 股代码")


def validate_symbol(symbol: str) -> str:
    """检查格式和市场前缀。实际是否有该股票由行情源确认。"""
    _exchange(symbol)
    return symbol


def latest_close_date() -> date:
    """上海时间可用收盘日的上限。节假日与停牌以实际返回的交易日为准。"""
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    day = now.date() if now.hour >= 15 else now.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def _parse_date(value: str) -> date:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{8}", value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError("请输入有效日期，格式为 YYYYMMDD")


def _cutoff(end_date: str | None) -> date:
    upper = latest_close_date()
    return upper if end_date is None else min(_parse_date(end_date), upper)


def _normalize(raw: pd.DataFrame, source: str, symbol: str, start: date, end: date) -> pd.DataFrame:
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        raise ValueError("指定区间无行情")
    if source == "东方财富":
        raw = raw.rename(columns={
            "日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
            "最低": "low", "成交量": "volume",
        })
    if not raw.columns.is_unique or not set(_COLUMNS).issubset(raw.columns):
        raise ValueError("行情字段缺失或重复")
    if "股票代码" in raw and not raw["股票代码"].eq(symbol).fillna(False).all():
        raise ValueError("股票代码与请求不符")
    bars = raw[_COLUMNS].copy()
    bars["date"] = pd.to_datetime(bars.date.astype("string"), format="%Y-%m-%d", errors="coerce")
    if bars.date.isna().any():
        raise ValueError("行情日期无效")
    bars = bars[bars.date.between(pd.Timestamp(start), pd.Timestamp(end))]
    bars = bars.drop_duplicates("date", keep="last").sort_values("date", ignore_index=True)
    if bars.empty:
        raise ValueError("指定区间无行情")

    values = bars[_COLUMNS[1:]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all() or (values <= 0).any().any():
        raise ValueError("价格或成交量无效")
    bars[_COLUMNS[1:]] = values
    if (bars.low > bars[["open", "close"]].min(axis=1)).any() or (
        bars.high < bars[["open", "close"]].max(axis=1)
    ).any():
        raise ValueError("日线价格区间无效")
    if source == "腾讯证券":
        # AKShare 1.20.39 腾讯接口已统一为股，东财直接返回手。
        bars["volume"] = bars.volume / 100
    bars.attrs["source"] = source
    bars.attrs["stale"] = (end - bars.date.iloc[-1].date()).days > 4
    return bars


def fetch_daily(
    symbol: str, start_date: str = "20180101", end_date: str | None = None, adjust: str = "hfq"
) -> pd.DataFrame:
    """先取腾讯日线，失败、过短或滞后时再取东方财富。双源失败时不返回模拟行情。"""
    exchange = _exchange(symbol)
    start, end = _parse_date(start_date), _cutoff(end_date)
    if start > end:
        raise ValueError("起始日不能晚于收盘截止日")
    if adjust not in ("qfq", "hfq", ""):
        raise ValueError("复权方式应为 qfq、hfq 或空字符串")

    return _download(symbol, start, end, adjust, exchange, ak.stock_zh_a_hist, {"period": "daily"})


def fetch_reference(symbol: str, start_date="20180101", end_date=None) -> pd.DataFrame:
    """沪深 300 价格指数与后复权宽基基金单独路由，避免与 A 股代码混淆。"""
    start, end = _parse_date(start_date), _cutoff(end_date)
    if start > end:
        raise ValueError("起始日不能晚于收盘截止日")
    if symbol == INDEX:
        return _download(symbol, start, end, "", "sh", ak.stock_zh_index_daily_em,
                         {"symbol": "sh" + symbol})
    if symbol not in ETFS:
        raise ValueError("未配置的参考品种")
    exchange = "sz" if symbol.startswith("15") else "sh"
    return _download(symbol, start, end, "hfq", exchange, ak.fund_etf_hist_em, {"period": "daily"})


def _download(symbol, start, end, adjust, exchange, backup, options):
    dates = dict(start_date=start.strftime("%Y%m%d"), end_date=end.strftime("%Y%m%d"))
    fallback = {"symbol": symbol, **options}
    if "period" in fallback:
        fallback["adjust"] = adjust
    # 窄区间本身凑不齐训练样本，不能据此判定上游缺数。
    long_window = np.busday_count(start, end + timedelta(days=1)) >= _MIN_HISTORY
    candidates = []
    failures = []
    for source, download, options in (
        ("腾讯证券", ak.stock_zh_a_hist_tx, {"symbol": exchange + symbol, "adjust": adjust}),
        ("东方财富", backup, fallback),
    ):
        try:
            raw = download(**options, **dates)
        except Exception as exc:
            # 两个上游可能返回不同的网络异常或解析异常，避免把请求内容暴露到前端。
            failures.append(f"{source}请求失败（{type(exc).__name__}）")
            continue
        try:
            bars = _normalize(raw, source, symbol, start, end)
        except ValueError as exc:
            failures.append(f"{source}{exc}")
            continue
        candidates.append(bars)
        if not bars.attrs["stale"] and (not long_window or len(bars) >= _MIN_HISTORY):
            break

    if candidates:
        # 优先满足建模行数，其次比较实际末日与覆盖长度，始终保留同一来源的整段日线。
        return max(candidates, key=lambda df: (len(df) >= _MIN_HISTORY, df.date.iloc[-1], len(df)))
    raise RuntimeError(f"{symbol} 行情不可用，" + "，".join(failures))


def fetch_quotes(symbol: str, history: pd.DataFrame) -> pd.DataFrame:
    """获取与模型末段逐日对应的未复权行情，供页面展示实际成交价。"""
    if not isinstance(history, pd.DataFrame) or history.empty or "date" not in history:
        raise RuntimeError("缺少可对齐的训练行情日期")
    days = history.date.tail(140)
    if not pd.api.types.is_datetime64_any_dtype(days) or days.isna().any():
        raise RuntimeError("训练行情日期无效")
    try:
        quotes = fetch_daily(
            symbol, start_date=days.iloc[0].strftime("%Y%m%d"),
            end_date=days.iloc[-1].strftime("%Y%m%d"), adjust="",
        )
    except ValueError as exc:
        raise RuntimeError("无法取得未复权行情") from exc
    if quotes.date.tolist() != days.tolist():
        raise RuntimeError("未复权行情与训练行情的交易日期不一致")
    return quotes


def demo_history(symbol: str, end_date: str | None = None) -> pd.DataFrame:
    """纯离线的工作日模拟行情。固定种子和起点，改变截止日不会改写过去。"""
    validate_symbol(symbol)
    return _simulated(int(symbol), end_date)


def _simulated(seed, end_date):
    days = pd.bdate_range("1988-01-01", _cutoff(end_date))
    if len(days) < 300:
        raise ValueError("演示区间过早，请选择 1990 年以后的日期")
    rng = np.random.default_rng(seed)
    base = rng.uniform(8, 95)
    shock, gap, top, bottom, activity = rng.normal(size=(len(days), 5)).T
    walk = pd.Series(shock * 0.016).cumsum()
    close = base * np.exp(walk - walk.ewm(span=250, adjust=False).mean())
    opening = close.shift(fill_value=base) * np.exp(gap * 0.004)
    bars = pd.DataFrame({
        "date": days,
        "open": opening.round(2),
        "close": close.round(2),
        "high": (np.maximum(opening, close) * (1 + abs(top) * 0.007)).round(2),
        "low": (np.minimum(opening, close) * (1 - abs(bottom) * 0.007)).round(2),
        "volume": (180000 * np.exp(0.25 * abs(shock) + 0.32 * activity)).round(),
    }).tail(300).reset_index(drop=True)
    bars.attrs["source"] = "离线演示"
    bars.attrs["stale"] = False
    return bars


def load_context(end: str, mode: str) -> pd.DataFrame:
    """同一截止日只需一组参考数据。失败品种不补模拟值，保留其余行情。"""
    if mode not in ("demo", "live"):
        raise ValueError("请选择真实行情或离线演示")
    _cutoff(end)
    feeds, issues = {}, []
    for code in (INDEX, *ETFS):
        try:
            bars = (_simulated(1_000_000 + int(code), end) if mode == "demo"
                    else fetch_reference(code, end_date=end))
        except (ValueError, RuntimeError):
            issues.append(f"{code} 参考行情不可用")
            continue
        feeds[code] = bars
    context = context_frame(feeds)
    # 比较同一批次实际有交易的日期，周末和共同休市日不会被当作断档。
    for code, bars in feeds.items():
        last = bars.date.iloc[-1]
        window = 60 if code == INDEX else 21
        if bars.attrs.get("stale") or last < context.index[-1]:
            issues.append(f"{code} 参考行情滞后，截至 {last.date()}")
        elif len(bars) < window or not context.index[-window:].isin(bars.date).all():
            issues.append(f"{code} 近 {window} 个交易日参考行情不足")
    context.attrs["issues"] = issues
    return context
