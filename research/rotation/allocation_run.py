"""复算股票池、持仓退出和风格预算。所有阶段共用冻结的信号日历。"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from research.broker import Fees
from research.results import STRESS
from research.rotation.allocation import Decision, Policy, stocks, targets, consolidate
from research.rotation.fund import hold, read_fund
from research.rotation.adaptive import rankings, regime
from research.rotation.evidence import annual
from research.rotation.experiment import stages
from research.rotation.industry_history import HISTORY, memberships
from research.rotation.allocation_report import CHOICE, RULES, curve, publish, sleeves
from research.rotation.panel import read_panel
from research.rotation.portfolio import industry_scores, satellite_ranks
from research.rotation.portfolio_run import CAPITAL, backtest
from study_data import DOCS, fingerprint, write_json

MODELS = {
    "weak": Policy("相对弱势退出", 1, exit="weak"),
    "decay": Policy("弱行业退出", 1, exit="decay"),
    "review": Policy("强股续持至多60日", 1, exit="review", horizon=60),
    "spread": Policy("弱势退出与单股上限10%", 2, exit="weak", cap=.10),
    "refill": Policy("弱势退出与候补递补", 2, exit="weak", refill=True),
    "reroute": Policy("分散递补与单股上限10%", 2, exit="weak", cap=.10, refill=True),
    "invest": Policy("弱势退出与目标80%", 2, exit="weak", exposure=.80),
    "balanced": Policy("风格轮动与双卫星", 3, exit="weak", style="balanced"),
    "light": Policy("风格轮动与轻卫星", 3, exit="weak", style="light"),
    "active": Policy("风格轮动与重卫星", 3, exit="weak", style="active"),
    "etf10": Policy("弱势退出与10% ETF", 4, exit="weak", etf=10),
    "etf20": Policy("弱势退出与20% ETF", 4, exit="weak", etf=20),
    "dual_etf": Policy("轻卫星与10% ETF", 4, exit="weak", style="light", etf=10),
    "dip": Policy("轻卫星与短线回调", 5, exit="weak", style="light", pullback=True),
    "anchor_chase": Policy("稳定核心与短线追涨", 5, exit="weak", exposure=.70, style="anchor"),
    "anchor": Policy("稳定核心与短线回调", 5, exit="weak", exposure=.70, style="anchor", pullback=True),
    "anchor_etf": Policy("稳定核心加10% ETF", 5, exit="weak", exposure=.70, style="anchor", pullback=True, etf=10),
    "no_exit": Policy("稳定核心不提前剔弱", 6, exposure=.70, style="anchor", pullback=True),
    "no_short": Policy("暂不投短线", 6, exit="weak", exposure=.70, style="anchor", pullback=True, omit="short"),
    "no_trend": Policy("暂不投趋势", 6, exit="weak", exposure=.70, style="anchor", pullback=True, omit="trend"),
    "full": Policy("75%核心与双卫星", 6, exit="weak", style="anchor", pullback=True),
    "full_etf": Policy("75%核心加10% ETF", 6, exit="weak", style="anchor", pullback=True, etf=10),
    "full_no_exit": Policy("75%核心不剔弱", 7, style="anchor", pullback=True),
    "full_no_short": Policy("75%核心不投短线", 7, exit="weak", style="anchor", pullback=True, omit="short"),
    "full_no_trend": Policy("75%核心不投趋势", 7, exit="weak", style="anchor", pullback=True, omit="trend"),
    "constant": Policy("固定卫星预算", 7, exit="weak", style="constant", pullback=True),
    "full_etf5": Policy("75%核心加5% ETF", 7, exit="weak", style="anchor", pullback=True, etf=5),
}


def strategies(number):
    return {name: spec for name, spec in MODELS.items() if spec.round <= number}


def signals(tape, x, market, groups, span):
    from research.rotation.portfolio import orders
    start, last = span
    panels = {}
    books = [{k: {} for k in ("fixed", "cautious", "light")} for _ in range(4)]
    for i in range(start, last + 1):
        state = regime(market.iloc[i])
        ranks = rankings(tape.symbols, x, i)
        heat, sectors = industry_scores(groups[i], x, i)
        ranks.update(satellite_ranks(tape.symbols, ranks, heat))
        rank = np.full(len(tape.symbols), len(tape.symbols) + 1)
        idx = ranks["stable"][0]
        rank[idx] = np.arange(1, len(idx) + 1)
        relative = x["r20"][i] - (market.index_close.iloc[i] / market.index_close.iloc[i-20] - 1)
        panels[i] = (state, {k: (ix[:24], score[:24]) for k, (ix, score) in ranks.items()},
                     x["adv"][i], relative, rank, heat)
        for offset, book in enumerate(books):
            for key in book:
                book[key][i] = orders(key, tape.symbols, x, i, ranks, state, i - start + offset)
    return panels, books, sectors


def plan(spec, panel, k):
    state, ranks, adv, relative, rank, heat = panel
    weights = targets(spec, state)
    names = {}
    h = {"core": spec.horizon, "trend": 20, "short": 3}
    for role in weights:
        start = 0 if role == "short" else 3 * (k % 4)
        indices = ranks[source(role, spec)][0]
        names[role] = tuple(map(int, indices[start:start + (12 if spec.refill else 3)]))
    return Decision(weights, names, h, adv, relative, rank, heat)


def source(role, spec):
    if role == 'short' and spec.pullback:
        return 'sector_dip'
    return {"core": "stable", "trend": "sector_trend", "short": "short"}[role]


def evaluate(tape, plans, span, spec, costs):
    budget = CAPITAL * spec.etf // 100
    stock = stocks(tape, plans, span, spec, CAPITAL - budget, costs)
    if not budget:
        return stock
    dates = tape.dates[span[0]:span[1]+1]
    bars = read_fund(DOCS / "v9-etf.csv", dates)
    return consolidate(stock, hold(bars, dates, budget, costs))


def summary(key, label, number, account, stress):
    stats = account.stats
    print(key, *(round(x*100, 3) for x in (stats["net_return"], stats["max_drawdown"],
          stats["avg_exposure"], stress.stats["net_return"])), flush=True)
    return dict(id=key, label=label, round=number, **stats, yearly=annual(account),
                stress=stress.stats["net_return"], stress_dd=stress.stats["max_drawdown"])


def controls(tape, book, span):
    rows = []
    pair = backtest(tape, book, span, Fees(), ["sector_cautious"])
    stressed = backtest(tape, book, span, STRESS, ["sector_cautious"])
    old = json.loads((DOCS / "v8-dashboard.json").read_bytes())["stages"]["continuous"]["accounts"]
    for key, title in (("fixed", "固定目标 75%"), ("sector_cautious", "v8 双仓")):
        row = summary("fixed" if key == "fixed" else "v8", title, 0, pair[key], stressed[key])
        saved = next(r for r in old if r["id"] == key)
        if any(row[k] != saved[k] for k in ("net_return", "max_drawdown", "fees", "stress", "trades")):
            raise ValueError("对照未复现")
        rows.append(row)
    return rows, pair


def beat(row, fixed):
    return row["net_return"] > fixed["net_return"] and row["max_drawdown"] <= fixed["max_drawdown"]


def exit_totals(trades):
    rows = []
    for reason, label in (("weak", "相对弱势"), ("resize", "仓位回调")):
        values = [t["credit"] for t in trades if t["exit_rule"] == reason and t["held"] < t["h"]]
        if values:
            rows.append(dict(label=label, count=len(values), value=round(sum(values), 2)))
    return rows


def run(out, dest, number):
    if dest.exists():
        raise FileExistsError("请使用新目录")
    tape, x, market, _, panel = read_panel(out)
    previous = json.loads((DOCS / "v8-selection.json").read_bytes())
    if (panel != previous["panel"] or fingerprint(HISTORY) != previous["history"]
            or fingerprint(DOCS / "v9-etf.csv") != "a8789a68805206a7e6d4e2acb981cb3f32ef696df2de201857303ff0f340dd77"):
        raise ValueError("行情面板版本不符")
    span = stages(tape)["continuous"]
    groups = memberships(tape)
    panels, books, sectors = signals(tape, x, market, groups, span)
    rows, pair = controls(tape, books[0], span)
    accounts = {"fixed": pair["fixed"], "v8": pair["sector_cautious"]}
    for key, spec in strategies(number).items():
        plans = {i: plan(spec, data, i-span[0]) for i, data in panels.items()}
        runs = [evaluate(tape, plans, span, spec, fees) for fees in (Fees(), STRESS)]
        rows.append(summary(key, spec.label, spec.round, *runs))
        accounts[key] = runs[0]
    dest.mkdir(parents=True)
    write_json(dest / "round.json", rows)
    if number < 7:
        return
    start, last = span
    selected = accounts[CHOICE]
    decisions = {i: plan(MODELS[CHOICE], data, i-start) for i, data in panels.items()}
    sensitivity = []
    for shift in range(4):
        if not shift:
            runs = accounts
        else:
            runs = {"fixed": backtest(tape, books[shift], span, Fees(), [])["fixed"]}
            for key in (CHOICE, "full_etf5", "weak", "constant"):
                spec = MODELS[key]
                plans = {i: plan(spec, data, i-start+shift) for i, data in panels.items()}
                runs[key] = evaluate(tape, plans, span, spec, Fees())
        for key in ("fixed", CHOICE, "full_etf5", "weak", "constant"):
            stats = runs[key].stats
            sensitivity.append(dict(shift=shift, model=key, net_return=stats["net_return"],
                                    max_drawdown=stats["max_drawdown"], win=beat(stats, runs["fixed"].stats)))
    page = dict(as_of=tape.dates[last], choice=CHOICE, rules=RULES, market=panels[last][0],
                sectors=sectors, accounts=rows, qualified=beat(selected.stats, rows[0]),
                curve=curve(tape, start, market, accounts), exits=exit_totals(selected.trades),
                sleeves=sleeves(tape, groups[last], panels[last], decisions[last], selected),
                rotation_wins=sum(x["win"] for x in sensitivity if x["model"] == CHOICE))
    checks = dict(panel=panel, rotation=sensitivity, policies={k: asdict(p) for k, p in MODELS.items()})
    publish(dest, page, accounts, checks, decisions, tape)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    cli.add_argument("--number", type=int, choices=range(1, 8), default=7)
    run(**vars(cli.parse_args()))
