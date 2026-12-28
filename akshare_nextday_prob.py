"""命令行入口，使用与网页相同的真实收盘行情和预测器。"""

import sys
from datetime import datetime
from pathlib import Path

from market import fetch_daily
from predictor import Predictor


def log_query(symbol: str, score: float, start_date, last_date, version: str) -> None:
    path = Path("logs/query.log")
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(
            f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
            f"{symbol} start_date={start_date} last_date={last_date} "
            f"score={score:.4f} kernel_version={version}\n"
        )


def main() -> int:
    symbol = input("请输入股票代码（如 600000 或 000001） ").strip()
    end_date = input("请输入截止日 YYYYMMDD，回车使用最近收盘日 ").strip() or None
    try:
        raw = fetch_daily(symbol, end_date=end_date)
        if raw.attrs["stale"]:
            print(f"警告，最近行情为 {raw.date.iloc[-1].date()}，距截止日超过 4 天，可能停牌或行情延迟。", file=sys.stderr)
        predictor = Predictor()
        features = predictor.add_features(raw)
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
    try:
        log_query(symbol, score, raw.date.iloc[0].date(), last_day.date(), predictor.getVersion())
    except OSError as exc:
        print(f"无法写入查询日志，{exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
