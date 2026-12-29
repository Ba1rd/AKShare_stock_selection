"""按已公开的历史行业表和冻结日线复算双仓。无需实时行情或任何未来标签。"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

from research.broker import Fees
from research.feeds import exchange_code
from research.results import STRESS
from research.rotation.adaptive import rankings, regime
from research.rotation.evidence import annual, benchmark, paired
from research.rotation.experiment import save_rows, stages
from research.rotation.industry_history import HISTORY, memberships
from research.rotation.leaders import names
from research.rotation.panel import read_panel
from research.rotation.portfolio import (
    MODELS, combine, diversified, industry_scores, ledger, lock, orders, passes, satellite_ranks,
)
from study_data import DOCS, fingerprint, write_json

CAPITAL = 1_000_000
CORE = ("fixed", "patient", "guard", "invest", "cycle", "cautious", "steady")


def curve(tape, market, start, joint, fixed):
    base = float(market.index_close.iloc[start])
    points = [dict(date=tape.dates[start], nav=1., fixed=1., benchmark=1., core=0., satellite=0.)]
    for i, (a, b) in enumerate(zip(joint.daily, fixed.daily, strict=True), start + 1):
        if a["date"] != b["date"] or a["date"] != tape.dates[i]:
            raise ValueError("对照日期不一致")
        points.append(dict(date=a["date"], nav=a["nav"]/CAPITAL, fixed=b["nav"]/CAPITAL,
                           benchmark=float(market.index_close.iloc[i])/base,
                           core=a["core"], satellite=a["satellite"]))
    return points


def process(tape, x, market, groups, start, stop, origin, plans, shifts):
    for i in range(start, stop):
        state = regime(market.iloc[i])
        ranks = rankings(tape.symbols, x, i)
        heat, sectors = industry_scores(groups[i], x, i)
        ranks.update(satellite_ranks(tape.symbols, ranks, heat))
        ranks["broad"] = diversified(ranks["sector"], groups[i])
        for key in plans:
            for offset, book in enumerate([plans, *shifts]):
                if key in book:
                    book[key][i] = orders(key, tape.symbols, x, i, ranks, state, i - origin + offset)
    return state, ranks, heat, sectors


def backtest(tape, plans, span, costs, models):
    accounts, cache = {}, {}

    def get(key, weight):
        if (key, weight) not in cache:
            cache[key, weight] = ledger(tape, plans[key], span, CAPITAL * weight // 100, costs)
        return cache[key, weight]

    accounts["fixed"] = get("fixed", 100)
    for key in models:
        spec = MODELS[key]
        accounts[key] = combine(get(spec.core, spec.weight), get(spec.satellite, 100 - spec.weight))
    return accounts


def evaluate(tape, market, plans, span, prior):
    runs = backtest(tape, plans, span, Fees(), MODELS)
    stress = backtest(tape, plans, span, STRESS, MODELS)
    fixed = runs["fixed"].stats
    old = next(row for row in prior["accounts"] if row["id"] == "fixed")
    if (any(fixed[k] != old[k] for k in ("net_return", "max_drawdown", "avg_exposure", "trades", "fees"))
            or stress["fixed"].stats["net_return"] != old["stress"]):
        raise ValueError("未复现上一版固定仓位")
    rows = [dict(id=k, label="固定目标 75%" if k == "fixed" else MODELS[k].label,
                 **run.stats, yearly=annual(run), stress=stress[k].stats["net_return"],
                 stress_dd=stress[k].stats["max_drawdown"], excess=run.stats["net_return"]-fixed["net_return"])
            for k, run in runs.items()]
    return dict(first=tape.dates[span[0] + 1], last=tape.dates[span[1]],
                benchmark=benchmark(market, *span), accounts=rows), runs


def sleeves(tape, last, groups, plans, choice, joint, ranks, heat):
    mapping = names()
    spec = MODELS[choice]
    close = joint.daily[-1]
    result = []
    for key, title, policy, weight in (("core", "核心仓", spec.core, spec.weight),
                                       ("satellite", "卫星仓", spec.satellite, 100-spec.weight)):
        plan = plans[policy][last]
        score = dict(zip(*ranks["stable" if policy in CORE else policy], strict=True))
        picks = []
        for symbol in plan.names:
            j = tape.symbols.index(symbol)
            picks.append(dict(code=exchange_code(symbol, tape.dates[last]), name=mapping[symbol],
                              score=float(score[j]), industry=groups[last, j] or "未分类",
                              sector=float(heat[j]) if math.isfinite(heat[j]) else None))
        result.append(dict(id=key, label=title, weight=weight/100, nav=close[key+"_nav"],
                           exposure=close[key], target=plan.risk, h=plan.h, picks=picks))
    return result


def run(out, dest):
    if dest.exists():
        raise FileExistsError("复算目录已存在，须使用新目录")
    tape, x, market, _, panel = read_panel(out)
    prior = json.loads((DOCS / "v7-dashboard.json").read_bytes())
    if panel != json.loads((DOCS / "v7-selection.json").read_bytes())["panel"]:
        raise ValueError("数据面板版本不符")
    groups = memberships(tape)
    bounds = stages(tape)
    start, cut = bounds["selection"]
    last = bounds["continuous"][1]
    plans = {key: {} for model in MODELS.values() for key in (model.core, model.satellite)}
    shifts = [{k: {} for k in plans} for _ in range(3)]
    process(tape, x, market, groups, start, cut, start, plans, shifts)
    train, first_runs = evaluate(tape, market, plans, bounds["selection"], prior["stages"]["selection"])
    choice, eligible = lock(train)
    dest.mkdir(parents=True)
    write_json(dest / "v8-selection.json", dict(panel=panel, history=fingerprint(HISTORY), choice=choice,
               eligible=eligible, selection=train, models={k: asdict(v) for k, v in MODELS.items()}))
    state, ranks, heat, sectors = process(tape, x, market, groups, cut, last+1, start, plans, shifts)
    reports, hashes, tests, sensitivity = {}, {}, {}, []
    for stage, span in bounds.items():
        if stage == "selection":
            report, runs = train, first_runs
        else:
            report, runs = evaluate(tape, market, plans, span, prior["stages"][stage])
        reports[stage] = report
        tests[stage] = paired(runs[choice], runs["fixed"])
        for shift, book in enumerate([plans, *shifts]):
            pair = runs if not shift else backtest(tape, book, span, Fees(), [choice])
            for key in ("fixed", choice):
                stats = pair[key].stats
                sensitivity.append(dict(stage=stage, shift=shift, model=key, net_return=stats["net_return"],
                                        max_drawdown=stats["max_drawdown"], avg_exposure=stats["avg_exposure"]))
        for field in ("daily", "events", "trades"):
            file = f"{stage}-{field}.csv"
            hashes[file] = save_rows(dest / file, [dict(model=k, **row)
                                     for k, run in runs.items() for row in getattr(run, field)])
        print(stage, choice, runs[choice].stats["net_return"], runs["fixed"].stats["net_return"], flush=True)
        if stage == "continuous":
            graph = curve(tape, market, start, runs[choice], runs["fixed"])
            funds = sleeves(tape, last, groups, plans, choice, runs[choice], ranks, heat)
    hashes["signals.csv"] = save_rows(dest / "signals.csv", [
        dict(policy=k, signal=tape.dates[i], rank=slot, symbol=s, h=p.h, target=p.risk, trim=p.trim,
             industry=groups[i, tape.symbols.index(s)], limit=p.liquidity[slot-1])
        for k, series in plans.items() for i, p in series.items() for slot, s in enumerate(p.names, 1)
    ])
    qualified = eligible and passes(choice, reports["validation"], reports["continuous"])
    page = dict(as_of=tape.dates[last], choice=choice, qualified=qualified, market=state, sleeves=funds,
                sectors=sectors, stages=reports, curve=graph)
    write_json(dest / "v8-dashboard.json", page)
    write_json(dest / "v8-checks.json", dict(hashes=hashes, paired=tests, rotation=sensitivity,
               snapshot=fingerprint(dest / "v8-dashboard.json"), selection=fingerprint(dest / "v8-selection.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="v6 冻结数据所在目录")
    cli.add_argument("--dest", type=Path, required=True, help="新的复算输出目录")
    run(**vars(cli.parse_args()))
