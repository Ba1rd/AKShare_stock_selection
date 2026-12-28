"""在交易区间一致的完整股票池上检验每日选股排名。"""

from fractions import Fraction


def summarize_ranking(histories: dict[str, list[dict]], top_k: int = 3) -> dict:
    """每只股票传入 walk_forward 的 records，无法评估的股票传入空列表。"""
    pool_size = len(histories)
    if pool_size < 2:
        raise ValueError("排名验证至少需要两只股票。")
    if type(top_k) is not int or not 1 <= top_k < pool_size:
        raise ValueError("top_k 必须是小于股票池数量的正整数。")

    by_stock = [
        {(r["date"], r["next_date"]): (symbol, r)
         for r in records if r["next_date"] is not None}
        for symbol, records in histories.items()
    ]
    intervals = sorted(set.intersection(*(set(rows) for rows in by_stock)))
    dates = len(intervals)
    if not dates:
        return dict(dates=0, pool_size=pool_size, top_k=top_k, daily=[],
                    start=None, end=None, top_rate=None, pool_rate=None, lift=None)

    daily = []
    top_hits = pool_hits = 0
    for date, next_date in intervals:
        rows = sorted((stock[date, next_date] for stock in by_stock),
                      key=lambda pair: (-pair[1]["score"], pair[0]))
        cutoff = rows[top_k - 1][1]["score"]
        above = sum(r["score"] > cutoff for _, r in rows)
        tied = sum(r["score"] == cutoff for _, r in rows)
        # 第 k 名的同分股平分剩余名额，保留精确分数到最后一次除法。
        share = Fraction(top_k - above, tied)
        picks = []
        top_up = 0
        for symbol, row in rows[:above + tied]:
            weight = share if row["score"] == cutoff else 1
            top_up += weight * row["actual"]
            picks.append(dict(symbol=symbol, score=row["score"], actual=row["actual"],
                              weight=float(weight)))
        pool_up = sum(r["actual"] for _, r in rows)
        top_hits += top_up
        pool_hits += pool_up
        daily.append(dict(date=date, next_date=next_date, picks=picks,
                          top_rate=float(top_up / top_k), pool_rate=pool_up / pool_size))

    top_rate = float(top_hits / (dates * top_k))
    pool_rate = pool_hits / (dates * pool_size)
    return dict(dates=dates, pool_size=pool_size, top_k=top_k, daily=daily,
                start=intervals[0][0], end=intervals[-1][0],
                top_rate=top_rate, pool_rate=pool_rate, lift=top_rate - pool_rate)
