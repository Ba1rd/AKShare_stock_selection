"""逐日扩窗检验和批量命令行入口。导入模块不拉取行情或配置日志。"""

import argparse
import random
from pathlib import Path

import pandas as pd

from predictor import MIN_TRAIN_ROWS, Predictor, trade_dates


def _summary(records):
    n = len(records)
    if not n:
        return dict(count=0, accuracy=None, baseline=None, brier=None, records=[])
    hits = sum((r["score"] > 0.5) == r["actual"] for r in records)
    baseline_hits = sum(r["baseline_up"] == r["actual"] for r in records)
    squared_error = sum((r["score"] - r["actual"]) ** 2 for r in records)
    return dict(count=n, accuracy=hits / n, baseline=baseline_hits / n,
                brier=squared_error / n, records=records)


def walk_forward(featured: pd.DataFrame, periods=20) -> dict:
    """在最近 periods 个结果已知的交易日上检验。记录日期为特征日。"""
    if featured.empty or periods == 0:
        return _summary([])
    if periods < 0:
        raise ValueError("检验期数不能为负。")
    known = featured.dropna(subset=["target_up_next"])
    dates = trade_dates(known["date"])
    if not known["target_up_next"].isin([0, 1]).all():
        raise ValueError("涨跌结果只能为 0 或 1。")
    records = []
    for i in range(max(MIN_TRAIN_ROWS, len(known) - periods), len(known)):
        # 在 T 日收盘后，只有 T-1 及以前的特征对应的标签已揭晓。
        train = known.iloc[:i]
        labels = train["target_up_next"]
        if labels.nunique() < 2:
            continue
        predictor = Predictor()
        predictor.fit(train)
        today = known.iloc[i:i + 1].drop(columns="target_up_next")
        score = predictor.predict(today)
        records.append({
            "date": dates.iloc[i].date().isoformat(),
            "score": score,
            "actual": int(known["target_up_next"].iloc[i]),
            "baseline_up": int(labels.mean() > 0.5),
        })
    return _summary(records)


def get_stock_list(from_file="stock_codes.txt"):
    """保留代码前导零，跳过空行和重复项。"""
    with Path(from_file).open(encoding="utf-8-sig") as file:
        return list(dict.fromkeys(line.strip() for line in file if line.strip()))


def _print_summary(name, result):
    if not result["count"]:
        print(f"{name}样本数 0  无可评估样本")
        return
    print(f"{name}样本数 {result['count']}  准确率 {result['accuracy']:.2%}  "
          f"多数类基准 {result['baseline']:.2%}  Brier {result['brier']:.4f}")


def run_evaluation(total_stocks=20, predictions_per_stock=5, *,
                   from_file="stock_codes.txt", seed=42):
    """按股票抽样，按逐日记录汇总。单只股票失败时继续其余评估。"""
    from market import fetch_daily

    symbols = get_stock_list(from_file)
    selected = random.Random(seed).sample(symbols, min(total_stocks, len(symbols)))
    records = []
    for symbol in selected:
        try:
            features = Predictor().add_features(fetch_daily(symbol))
            result = walk_forward(features, periods=predictions_per_stock)
        except Exception as error:
            print(f"{symbol}  评估失败  {error}")
            continue
        _print_summary(symbol + "  ", result)
        records.extend(result["records"])
    total = _summary(records)
    _print_summary("总", total)
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description="批量检验次日上涨分数")
    parser.add_argument("--file", default="stock_codes.txt", help="股票代码文件，每行一只")
    parser.add_argument("--stocks", type=int, default=20, help="随机抽取的股票数")
    parser.add_argument("--periods", type=int, default=5, help="每只股票最近检验期数")
    parser.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    args = parser.parse_args(argv)
    if args.stocks <= 0 or args.periods <= 0:
        parser.error("股票数和检验期数必须为正数。")
    try:
        run_evaluation(args.stocks, args.periods, from_file=args.file, seed=args.seed)
    except (OSError, UnicodeError) as error:
        parser.error(f"无法读取股票代码文件  {error}")


if __name__ == "__main__":
    main()
