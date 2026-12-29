"""发布连续账户结果，包含每日权重、现金流和起点敏感性。"""
from math import isfinite

from research.feeds import exchange_code
from research.rotation.evidence import paired
from research.rotation.experiment import save_rows
from research.rotation.industry_history import HISTORY
from research.rotation.leaders import names
from research.rotation.portfolio_run import CAPITAL
from study_data import DOCS, fingerprint, write_json

CHOICE = "full"
RULES = dict(
    exit="核心和趋势持满 5 日后，若近 20 日涨幅落后沪深300超过 4 个百分点，且低波动综合排名在 120 名以外，次日收盘尝试卖出。",
    allocation="先补核心，再补趋势和短线。卖款下一交易日才能用于买入。每只股票每日最多申报一笔买单，单股新增后预算不超过组合的 15%。",
    style="通常核心目标 75%。短线活跃时趋势 4%、短线 6%，其余时间短线关闭、趋势 2% 至 10%。压力日只保留 65% 核心目标。"
)


def sleeves(tape, groups, panel, decision, run):
    mapping = names()
    result = []
    _, ranks, _, _, _, heat = panel
    roles = (("core", "核心仓", "stable"), ("trend", "趋势仓", "sector_trend"),
             ("short", "短线仓", "sector_dip"))
    last = run.daily[-1]
    for role, label, factor in roles:
        scores = dict(zip(*ranks[factor], strict=True))
        picks = []
        for j in decision.names[role]:
            s = tape.symbols[j]
            picks.append(dict(name=mapping[s], code=exchange_code(s, last["date"]),
                              industry=groups[j] or "未分类", score=float(scores[j]),
                              sector=float(heat[j]) if isfinite(heat[j]) else None))
        result.append(dict(id=role, label=label, h=decision.horizons[role],
                           target=decision.targets[role], exposure=last[role], picks=picks))
    result.append(dict(id="etf", label="ETF 底仓", h=0, exposure=0., target=0., picks=[]))
    return result


def curve(tape, start, market, runs):
    base = float(market.index_close.iloc[start])
    points = [dict(date=tape.dates[start], nav=1., fixed=1., v8=1., benchmark=1.,
                   core=0., trend=0., short=0., etf=0., drawdown=0.)]
    series = (runs[k].daily for k in (CHOICE, "fixed", "v8"))
    for i, (a, b, c) in enumerate(zip(*series, strict=True), start+1):
        if not (tape.dates[i] == a["date"] == b["date"] == c["date"]):
            raise ValueError("组合日期未对齐")
        points.append(dict(date=a["date"], nav=a["nav"]/CAPITAL, fixed=b["nav"]/CAPITAL,
                           v8=c["nav"]/CAPITAL, benchmark=float(market.index_close.iloc[i])/base,
                           core=a["core"], trend=a["trend"], short=a["short"], etf=0., drawdown=a["drawdown"]))
    return points


def publish(dest, dashboard, runs, checks, decisions, tape):
    hashes = {}
    for field in ("daily", "trades", "events"):
        path = dest / f"{field}.csv"
        hashes[path.name] = save_rows(path, [dict(model=k, **row)
                                       for k, run in runs.items() for row in getattr(run, field)])
    rows = [dict(signal=tape.dates[i], sleeve=role, target=day.targets[role], h=day.horizons[role],
                 candidate=tape.symbols[j], rank=pos)
            for i, day in decisions.items() for role, idx in day.names.items() for pos, j in enumerate(idx, 1)]
    hashes["signals.csv"] = save_rows(dest / "signals.csv", rows)
    write_json(dest / "v9-dashboard.json", dashboard)
    write_json(dest / "v9-checks.json", dict(**checks, hashes=hashes, industry=fingerprint(HISTORY),
               fund=fingerprint(DOCS / "v9-etf.csv"), dashboard=fingerprint(dest / "v9-dashboard.json"),
               paired=paired(runs[CHOICE], runs["fixed"])))
