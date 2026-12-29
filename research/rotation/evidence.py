"""独立核账、截面诊断、归因和成对区块区间。没有拟合或调仓逻辑。"""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd


def cents(value):
    return round(100 * value)


def audit(run):
    cash = initial = cents(run.stats["initial"])
    flow = Counter()
    buys = {}
    closed = {}
    prior = {b['date']: a['date'] for a, b in zip(run.daily, run.daily[1:])}
    for row in run.events:
        if row["reason"] != "filled" and row["side"] != "writeoff":
            continue
        paid = sum(cents(row.get(k, 0)) for k in ("commission", "stamp", "transfer", "slippage"))
        buy = row["side"] == "buy"
        net = cents(row["value"]) * (-1 if buy else 1) - paid
        if net != cents(row["cash_flow"]):
            raise ValueError("订单费用不平")
        flow[row["date"]] += net
        k = row["signal"], row["symbol"]
        if buy:
            if k in buys or row["date"] <= row["signal"]:
                raise ValueError("买入重复或时点错误")
            buys[k] = (row["date"], -net, row["shares"])
        else:
            if k not in buys or row["date"] <= buys[k][0] or row["shares"] != buys[k][2]:
                raise ValueError("违反 T+1 或数量不符")
            reduction = row.get("reduce_signal")
            if reduction is not None and reduction != prior.get(row["date"]):
                raise ValueError("提前减仓时点错误")
            closed[k] = (buys.pop(k)[1], net, reduction)
    realized = 0
    for trade in run.trades:
        key = trade["signal"], trade["symbol"]
        amounts = cents(trade["debit"]), cents(trade["credit"])
        if (
            closed.pop(key, None) != (*amounts, trade.get("reduce_signal"))
            or cents(trade["pnl"]) != amounts[1] - amounts[0]
            or (trade["held"] < trade["h"] and trade["reason"] != "delisted" and not trade.get("reduce_signal"))
            or abs(trade["return"] - (amounts[1] / amounts[0] - 1)) > 1e-12
        ):
            raise ValueError("平仓记录不一致")
        realized += amounts[1] - amounts[0]
    peak = previous = initial
    for day in run.daily:
        cash += flow[day["date"]]
        nav = cash + cents(day["marked"])
        peak = max(peak, nav)
        if (
            cash != cents(day["cash"])
            or cash < 0
            or nav != cents(day["nav"])
            or abs(day["daily_return"] - (nav / previous - 1)) > 1e-12
            or abs(day["drawdown"] - (1 - nav / peak)) > 1e-12
        ):
            raise ValueError("日终净值、现金或回撤不平")
        previous = nav
    if (
        closed
        or len(buys) != run.stats["open_count"]
        or cash != initial + realized - sum(v[1] for v in buys.values())
        or nav != cents(run.stats["final"])
        or abs(run.stats["max_drawdown"] - max(d["drawdown"] for d in run.daily)) > 1e-12
    ):
        raise ValueError("未结算持仓或资金不平")


def settlement(run):
    """同一信号日已成交批次全部结算才统计。拒单不充作收益为零。"""
    bought = Counter(e["signal"] for e in run.events if e["side"] == "buy" and e["reason"] == "filled")
    pnl = Counter()
    sold = Counter()
    debit = Counter()
    for t in run.trades:
        d = t["signal"]
        sold[d] += 1
        pnl[d] += cents(t["pnl"])
        debit[d] += cents(t["debit"])
    group = [pnl[d] / debit[d] for d in bought if sold[d] == bought[d]]
    return dict(
        closed_groups=len(group),
        incomplete_groups=len(bought) - len(group),
        group_win=float(np.mean(np.array(group) > 0)) if group else None,
        mean_group=float(np.mean(group)) if group else None,
        average_held=float(np.mean([t["held"] for t in run.trades])) if run.trades else None,
    )


def attribution(run, states, by="signal"):
    buckets = defaultdict(list)
    for t in run.trades:
        buckets[states[t[by]]].append(t)
    return {
        key: dict(
            trades=len(rows),
            win=sum(t["pnl"] > 0 for t in rows) / len(rows),
            mean=float(np.mean([t["return"] for t in rows])),
            pnl=sum(cents(t["pnl"]) for t in rows) / 100,
        )
        for key, rows in buckets.items()
    }


def paired(a, b, size=20, draws=2000):
    if [d["date"] for d in a.daily] != [d["date"] for d in b.daily]:
        raise ValueError("配对日期不一致")
    series = np.array([[d["daily_return"] for d in run.daily] for run in (a, b)])
    n = series.shape[1]
    rng = np.random.default_rng(20261228)
    anchors = rng.integers(n, size=(draws, (n + size - 1) // size))
    idx = ((anchors[:, :, None] + np.arange(size)) % n).reshape(draws, -1)[:, :n]
    gap = np.prod(1 + series[0, idx], axis=1) - np.prod(1 + series[1, idx], axis=1)
    return dict(
        difference=a.stats["net_return"] - b.stats["net_return"],
        days=n,
        block=size,
        draws=draws,
        ci=np.quantile(gap, [0.025, 0.975]).tolist(),
    )


def ic_report(score, y, exits, eligible, first, last):
    """按日等权、实际退出日不晚于阶段末。分组以信号分数升序，边界同分按名单顺序。"""
    daily, groups = [], []
    count = 0
    for i in range(first, last):
        ok = eligible[i] & np.isfinite(score[i]) & np.isfinite(y[i]) & (exits[i] >= 0) & (exits[i] <= last)
        if ok.sum() < 10:
            continue
        values = score[i, ok]
        returns = y[i, ok]
        if np.ptp(values) == 0 or np.ptp(returns) == 0:
            continue
        order = np.argsort(values, kind="stable")
        ranks = pd.DataFrame({"s": values, "y": returns}).rank().to_numpy()
        ic = float(np.corrcoef(ranks.T)[0, 1])
        daily.append(ic)
        groups.append([float(returns[idx].mean()) for idx in np.array_split(order, 5)])
        count += len(values)
    if not daily:
        return dict(days=0, observations=0, ic=None, positive=None, quintiles=[], spread=None)
    means = np.mean(groups, axis=0).tolist()
    return dict(
        days=len(daily),
        observations=count,
        ic=float(np.mean(daily)),
        positive=float(np.mean(np.asarray(daily) > 0)),
        quintiles=means,
        spread=means[-1] - means[0],
    )


def annual(run):
    nav = run.stats["initial"]
    reports = {}
    for year in sorted({row["date"][:4] for row in run.daily}):
        daily = [r for r in run.daily if r["date"][:4] == year]
        curve = np.array([nav] + [d["nav"] for d in daily])
        reports[year] = dict(
            net_return=curve[-1].item() / nav - 1,
            days=len(daily),
            day_win=float(np.mean(np.diff(curve) > 0)),
            max_drawdown=float(np.max(1 - curve / np.maximum.accumulate(curve))),
        )
        nav = daily[-1]["nav"]
    return reports


def benchmark(m, first, last):
    nav = m.index_close.iloc[first : last + 1].to_numpy()
    return dict(
        net_return=float(nav[-1] / nav[0] - 1),
        day_win=float(np.mean(np.diff(nav) > 0)),
        max_drawdown=float(np.max(1 - nav / np.maximum.accumulate(nav))),
    )


def cohorts(run):
    """信号日级对账。未全部结算者保留已结算金额，但不提供整组收益率。"""
    data = {}
    held = Counter()
    for day in run.daily:
        s = day["signal"]
        data[s] = dict(
            signal=s,
            planned_buy=day["date"],
            h=day["h"],
            risk=day["multiplier"],
            attempts=0,
            bought=0,
            sold=0,
            debit=0,
            credit=0,
            last_sale=None,
        )
    for e in run.events:
        if e["side"] != "buy":
            continue
        r = data[e["signal"]]
        r["attempts"] += 1
        if e["reason"] == "filled":
            r["bought"] += 1
            r["debit"] -= cents(e["cash_flow"])
    for t in run.trades:
        r = data[t["signal"]]
        r["sold"] += 1
        r["credit"] += cents(t["credit"])
        held[t["signal"]] += t["held"]
        r["last_sale"] = max(t["sell"], r["last_sale"] or "")
    for s, r in data.items():
        r["completed"] = bool(r["bought"] and r["bought"] == r["sold"])
        r["return"] = r["credit"] / r["debit"] - 1 if r["completed"] else None
        r["held"] = held[s] / r["sold"] if r["completed"] else None
        r["debit"] /= 100
        r["credit"] /= 100
    return list(data.values())


def conditional(m, groups, first, last):
    """用相同信号日比较已完成的四种期限。未来收益仅供描述，绝不进入规则。"""
    keys = ("net2", "net3", "net20", "net60")
    index = m.index_close.to_numpy()
    days = m.index[first:last].strftime("%Y-%m-%d").tolist()
    if any([g["signal"] for g in groups[k]] != days for k in keys):
        raise ValueError("同日对照未对齐")
    result = {}
    for variable in ("quant_state", "pressure", "persistent", "relay"):
        result[variable] = {}
        values = m[variable].iloc[first:last].to_numpy()
        for level in pd.unique(values):
            subset = np.flatnonzero(values == level)
            common = [j for j in subset if all(groups[k][j]["completed"] for k in keys)]
            valid = first + subset
            valid = valid[valid + 20 <= last]
            change = index[valid + 20] / index[valid] - 1
            row = dict(
                signals=len(subset),
                common=len(common),
                index_n=len(change),
                index20=float(np.mean(change)) if len(change) else None,
                index_win=float(np.mean(change > 0)) if len(change) else None,
            )
            for key in keys:
                cohort = groups[key]
                attempts = sum(cohort[j]["attempts"] for j in subset)
                bought = sum(cohort[j]["bought"] for j in subset)
                returns = np.array([cohort[j]["return"] for j in common])
                duration = np.array([cohort[j]["held"] for j in common])
                row[key] = dict(
                    attempts=attempts,
                    bought=bought,
                    fill=bought / attempts if attempts else None,
                    net=float(returns.mean()) if common else None,
                    win=float(np.mean(returns > 0)) if common else None,
                    held=float(duration.mean()) if common else None,
                    per_day=float((returns / duration).mean()) if common else None,
                )
            result[variable][str(level)] = row
    return result
