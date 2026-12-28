"""命令行入口，使用与网页相同的真实收盘行情和预测器。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from market import fetch_daily, load_context
from predictor import DEFAULT_MODEL, MODEL_NAMES, Predictor
from signals import describe


def log_query(symbol: str, score: float, start_date, last_date, version: str) -> None:
    path = Path("logs/query.log")
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(
            f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
            f"{symbol} start_date={start_date} last_date={last_date} "
            f"score={score:.4f} kernel_version={version}\n"
        )


def main(argv=()) -> int:
    parser = argparse.ArgumentParser(description="次日评分和市场环境")
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    symbol = input("请输入股票代码（如 600000 或 000001） ").strip()
    end_date = input("请输入截止日 YYYYMMDD，回车使用最近收盘日 ").strip() or None
    try:
        raw = fetch_daily(symbol, end_date=end_date)
        if raw.attrs["stale"]:
            print(f"警告，最近行情为 {raw.date.iloc[-1].date()}，距截止日超过 4 天，可能停牌或行情延迟。", file=sys.stderr)
        predictor = Predictor.from_name(args.model)
        reference = load_context(raw.date.iloc[-1].strftime("%Y%m%d"), "live")
        features = predictor.add_features(raw, reference)
        last_day = raw.date.iloc[-1]
        if features.empty or features.date.iloc[-1] != last_day:
            raise ValueError("最新交易日特征不足，请检查行情或更换截止日")
        predictor.fit(features)
        score = predictor.predict(features)
    except (ValueError, RuntimeError) as exc:
        print(f"无法预测，{exc}", file=sys.stderr)
        return 1

    print(f"{symbol}  {raw.attrs['source']}后复权  收盘日 {last_day.date()}")
    print(f"下一交易日上涨分数（未校准） {score:.4f}")
    print(f"评分模型 {args.model}  训练样本 {predictor.samples}")
    signals = describe(features)
    v, m = signals["volume"], signals["market"]
    ratio = f"{v['ratio']:.2f} 倍" if v["ratio"] is not None else "未知"
    print(f"20 日量比 {ratio}  {v['state']}{v['direction']}  沪深300 指数 {m['state']}")
    for fund in signals["etfs"]:
        points = f"{fund['score']:+.0f} 分" if fund["score"] is not None else "无评分"
        print(f"{fund['symbol']} {fund['name']} ETF  {fund['state']}  {points}")
    for issue in signals["issues"]:
        print(issue, file=sys.stderr)
    try:
        log_query(symbol, score, raw.date.iloc[0].date(), last_day.date(),
                  f"{predictor.getVersion()} model={args.model}")
    except OSError as exc:
        print(f"无法写入查询日志，{exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
