"""逐日扩窗检验和批量命令行入口。导入模块不拉取行情或配置日志。"""

import argparse
import random
from pathlib import Path
from threading import Lock

import pandas as pd

from predictor import DEFAULT_MODEL, MIN_TRAIN_ROWS, MODEL_NAMES, Predictor, trade_dates


def _summary(records):
    n = len(records)
    if not n:
        return dict(count=0, accuracy=None, baseline=None, brier=None, brier_prior=None, records=[])
    hits = sum((r["score"] > 0.5) == r["actual"] for r in records)
    baseline_hits = sum(r["baseline_up"] == r["actual"] for r in records)
    squared_error = sum((r["score"] - r["actual"]) ** 2 for r in records)
    prior_error = sum((r["prior"] - r["actual"]) ** 2 for r in records)
    return dict(count=n, accuracy=hits / n, baseline=baseline_hits / n,
                brier_prior=prior_error / n,
                brier=squared_error / n, records=records)


def walk_forward(featured: pd.DataFrame, periods=20) -> dict:
    """在最近 periods 个结果已知的交易日上检验。记录日期为特征日。"""
    return SnapshotEvaluation().run(featured, periods)


class SnapshotEvaluation:
    """同一份不可变行情只训练一次每个截点。不同窗口共享逐日结果。"""

    def __init__(self):
        self._lock = Lock()
        self._frame = None
        self._records = {}

    def run(self, featured, periods):
        with self._lock:
            if self._frame is not featured:
                self._frame = featured
                self._records.clear()
            return _evaluate(featured, periods, self._records)


def _evaluate(featured, periods, cache):
    if featured.empty or periods == 0:
        return _summary([])
    if periods < 0:
        raise ValueError("检验期数不能为负。")
    dates = trade_dates(featured["date"]).dt.strftime("%Y-%m-%d")
    labeled = featured["target_up_next"].notna()
    if not featured.loc[labeled, "target_up_next"].isin([0, 1]).all():
        raise ValueError("涨跌结果只能为 0 或 1。")
    predictor = Predictor.for_frame(featured)
    valid = predictor.usable(featured)
    next_dates = dates.shift(-1)[valid]
    dates = dates[valid]
    known = featured[valid]
    # 窗口按原始结果日数计，缺少参考数据不会向前多取旧记录。
    in_window = int(valid[labeled].tail(periods).sum())
    records = []
    for i in range(max(MIN_TRAIN_ROWS, len(known) - in_window), len(known)):
        if i in cache:
            records.append(cache[i].copy())
            continue
        # 在 T 日收盘后，只有 T-1 及以前的特征对应的标签已揭晓。
        train = known.iloc[:i]
        labels = train["target_up_next"]
        if labels.nunique() < 2:
            continue
        predictor.fit(train)
        today = known.iloc[i:i + 1].drop(columns="target_up_next")
        score = predictor.predict(today)
        prior = predictor.prior
        cache[i] = {
            "date": dates.iloc[i],
            "next_date": next_dates.iloc[i] if pd.notna(next_dates.iloc[i]) else None,
            "prior": prior,
            "score": score,
            "actual": int(known["target_up_next"].iloc[i]),
            "baseline_up": int(prior > 0.5),
        }
        records.append(cache[i].copy())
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
          f"多数类基准 {result['baseline']:.2%}  Brier {result['brier']:.4f}  "
          f"历史频率 Brier {result['brier_prior']:.4f}")


def _print_ranking(result):
    pool = f"排名验证  股票池 {result['pool_size']} 只"
    if not result["dates"]:
        print(f"{pool}  全池无可比较的共同交易区间")
        return
    print(f"{pool}  共同评分日 {result['dates']} 天（{result['start']} 至 {result['end']}）")
    print(f"前 {result['top_k']} 名次日上涨率 {result['top_rate']:.2%}  "
          f"全池次日上涨率 {result['pool_rate']:.2%}  相差 {result['lift'] * 100:+.2f} 个百分点")


def run_evaluation(total_stocks=20, predictions_per_stock=5, *,
                   from_file="stock_codes.txt", seed=42, end_date=None, top_k=None, model=DEFAULT_MODEL):
    """按股票抽样，按逐日记录汇总。排名只比较全池共同的交易区间。"""
    from datetime import date

    import market
    from ranking import summarize_ranking

    fetch_options = {}
    if end_date is not None:
        try:
            if not isinstance(end_date, str) or not end_date.isdecimal():
                raise ValueError
            end = date.fromisoformat(end_date)
        except ValueError:
            raise ValueError("请输入有效截止日，格式为 YYYYMMDD。") from None
        if not date(2018, 1, 1) <= end <= market.latest_close_date():
            raise ValueError("截止日须在 2018 年起至最近收盘日之间。")
        fetch_options["end_date"] = end_date

    symbols = get_stock_list(from_file)
    selected = random.Random(seed).sample(symbols, min(total_stocks, len(symbols)))
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k < len(selected)):
        raise ValueError(f"--top-k 必须是小于抽样股票池数量（{len(selected)}）的正整数。")
    # 失败的股票保留空记录，避免悄悄缩小排名范围。
    predictor = Predictor.from_name(model)
    context = None
    if predictor.profile in ("market", "full"):
        cutoff = end_date or market.latest_close_date().strftime("%Y%m%d")
        context = market.load_context(cutoff, "live")
        for issue in context.attrs.get("issues", []):
            print(issue)
    histories = {symbol: [] for symbol in selected}
    records = []
    for symbol in selected:
        try:
            bars = market.fetch_daily(symbol, **fetch_options)
            features = predictor.add_features(bars, context)
            result = walk_forward(features, periods=predictions_per_stock)
        except Exception as error:
            print(f"{symbol}  评估失败  {error}")
            continue
        _print_summary(symbol + "  ", result)
        records.extend(result["records"])
        if top_k is not None:
            if bars.attrs.get("stale"):
                print(f"{symbol}  行情滞后，无法验证全池排名")
            else:
                histories[symbol] = result["records"]
    total = _summary(records)
    _print_summary("总", total)
    if top_k is not None:
        total["ranking"] = summarize_ranking(histories, top_k)
        _print_ranking(total["ranking"])
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description="批量检验次日上涨分数")
    parser.add_argument("--file", default="stock_codes.txt", help="股票代码文件，每行一只")
    parser.add_argument("--stocks", type=int, default=20, help="随机抽取的股票数")
    parser.add_argument("--periods", type=int, default=5, help="每只股票最近检验期数")
    parser.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    parser.add_argument("--end", metavar="YYYYMMDD", help="行情截止日，默认最近收盘日")
    parser.add_argument("--top-k", type=int, metavar="K", help="比较评分前 K 名与抽样全池的次日上涨率")
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL, help="因子组合")
    args = parser.parse_args(argv)
    if args.stocks <= 0 or args.periods <= 0:
        parser.error("股票数和检验期数必须为正数。")
    try:
        run_evaluation(args.stocks, args.periods, from_file=args.file, seed=args.seed,
                       end_date=args.end, top_k=args.top_k, model=args.model)
    except (OSError, UnicodeError) as error:
        parser.error(f"无法读取股票代码文件  {error}")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
