"""固定的因子选择与复验规则。只接受同池、同预测日和同结果日的比较。"""

from collections import defaultdict
from statistics import mean

from evaluate_predictor import _summary
from predictor import CANDIDATES
from ranking import summarize_ranking
from signals import ETFS, REGIMES, fund_state, volume_state
from study_data import POOLS

SHRINK = .35


def trial_names():
    return ["legacy"] + [key for name in CANDIDATES for key in (name, name + "@35")]


def common_days(results, start, end):
    members = set(results["legacy"])
    ranges = []
    for histories in results.values():
        if set(histories) != members:
            raise ValueError("方案的股票池不一致")
        for records in histories.values():
            ranges.append({(r["date"], r["next_date"]) for r in records
                           if r["next_date"] and start <= r["next_date"] <= end})
    if not ranges or not (days := set.intersection(*ranges)):
        raise ValueError("无全池共同交易区间")
    return sorted(days)


def _metrics(records):
    result = _summary(records)
    del result["records"]
    result["up_rate"] = mean(r["actual"] for r in records)
    return result


def compare(results, days):
    """同一次拟合重用原始输出和该截点的标签频率，生成预先指定的收缩对照。"""
    matched = {}
    keep = set(days)
    for name, histories in results.items():
        paired = {s: [r for r in records if (r["date"], r["next_date"]) in keep]
                  for s, records in histories.items()}
        if any([(r["date"], r["next_date"]) for r in rows] != days for rows in paired.values()):
            raise ValueError("比较区间不完整或顺序错误")
        matched[name] = paired
        if name != "legacy":
            matched[name + "@35"] = {
                s: [dict(r, score=SHRINK * r["score"] + (1 - SHRINK) * r["prior"]) for r in rows]
                for s, rows in paired.items()
            }

    scores = {}
    for name, histories in matched.items():
        rows = [r for records in histories.values() for r in records]
        rank = summarize_ranking(histories, 3)
        scores[name] = {**_metrics(rows),
                        **{k: rank[k] for k in ("dates", "top_rate", "pool_rate", "lift")}}
    return scores, matched


def select(results):
    if set(results) != set(trial_names()):
        raise ValueError("选择窗口必须包含完整对照组与全部候选")
    if any(m["dates"] < 180 for m in results.values()):
        raise ValueError("共同区间不足 180 个")
    options = [name for name in trial_names() if name != "legacy"]
    cutoff = min(results[k]["brier"] for k in options) + .0001
    near = [k for k in options if results[k]["brier"] <= cutoff]
    return min(near, key=lambda k: (len(CANDIDATES[k.split("@")[0]]), results[k]["brier"]))


def deployment(selection, pools):
    """复验只检验已冻结的候选，不用复验指标重新选择。"""
    key = select(selection)
    if set(pools) != set(POOLS):
        raise ValueError("必须完成全部三个固定股票池的复验")
    wins = [name for name, rows in pools.items()
            if rows[key]["brier"] < min(rows["legacy"]["brier"], rows[key]["brier_prior"])]
    lift = mean(rows[key]["lift"] for rows in pools.values())
    old = mean(rows["legacy"]["lift"] for rows in pools.values())
    checks = dict(
        selection_gain=selection[key]["brier"] < selection["legacy"]["brier"],
        coverage=all(min(r[key]["dates"], r["legacy"]["dates"]) >= 200 for r in pools.values()),
        two_pools=len(wins) >= 2,
        ranking=lift > 0 and lift >= old,
    )
    return dict(candidate=key, default=key if all(checks.values()) else "legacy",
                checks=checks, winning_pools=wins, mean_lift=lift, legacy_lift=old)


def split_reports(histories, features):
    """同一个样本可分别属于量能、大盘和四只 ETF 的一个状态。"""
    groups = defaultdict(lambda: defaultdict(list))
    for symbol, rows in histories.items():
        frame = features[symbol]
        fields = ["vol_ratio20", "regime", *(f"etf_{code}" for code in ETFS)]
        by_date = frame[fields].set_index(frame.date.dt.strftime("%Y-%m-%d")).to_dict("index")
        for row in rows:
            day = by_date[row["date"]]
            groups["volume"][volume_state(day["vol_ratio20"])].append(row)
            groups["market"][REGIMES.get(day["regime"], "未知")].append(row)
            for code in ETFS:
                groups[code][fund_state(day[f"etf_{code}"])].append(row)
    return {field: {state: _metrics(rows) for state, rows in states.items()}
            for field, states in groups.items()}
