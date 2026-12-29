"""从 v6 封存面板复算全部对照、区间、费用情景与最后一期展示数据。"""
import argparse
import json
from pathlib import Path

from research.feeds import exchange_code
from research.rotation import leaders
from research.rotation.adaptive import LABELS, allocate, evaluate_stage, lock_choice, rankings, regime
from research.rotation.evidence import paired
from research.rotation.experiment import save_rows, stages
from research.rotation.panel import read_panel
from research.rotation.resilience import baseline, rerank, run_account
from study_data import DOCS, fingerprint, write_json


def account_curve(daily, market, dates, states, plans, first):
    initial = float(market.index_close.iloc[first])
    result = []
    anchor = dict(date=dates[first], nav=1_000_000, exposure=0.)
    for i, row in enumerate([anchor, *daily], first):
        if row["date"] != dates[i]:
            raise ValueError("净值日期与基准不匹配")
        result.append(dict(date=dates[i], nav=row["nav"] / 1_000_000,
                           benchmark=float(market.index_close.iloc[i]) / initial,
                           exposure=row["exposure"], target=plans[i].risk,
                           bull=states[i]["bull"], short=states[i]["short"]))
    return result


def schedule(tape, x, market, original, first, stop, origin):
    plans = {key: {} for key in LABELS}
    states, ranks = {}, {}
    for i in range(first, stop):
        states[i] = regime(market.iloc[i])
        ranks[i] = rankings(tape.symbols, x, i)
        old = original[i]
        plans["base"][i] = rerank(tape.symbols, x, i, old.h, old.risk, "stable")
        for key in plans:
            if key != "base":
                plans[key][i], _ = allocate(key, tape.symbols, x, i, ranks[i], states[i], i - origin)
    return plans, states, ranks


def rotation_check(tape, x, plans, states, ranks, bounds, choice):
    """只移动四批轮转的起点，不重选模型。"""
    first, end = bounds["continuous"]
    report = []
    for shift in range(4):
        sequence = plans[choice] if not shift else {
            i: allocate(choice, tape.symbols, x, i, ranks[i], states[i], i - first + shift)[0]
            for i in range(first, end)
        }
        for stage, span in bounds.items():
            stats = run_account(tape, sequence, span).stats
            report.append(dict(shift=shift, stage=stage, net_return=stats["net_return"],
                               max_drawdown=stats["max_drawdown"], avg_exposure=stats["avg_exposure"]))
    return report


def dashboard(tape, x, market, plans, states, ranks, choice, reports, runs, first, noon):
    last = len(tape.dates) - 1
    curve = account_curve(runs[choice].daily, market, tape.dates, states, plans[choice], first)
    plan, scores = allocate(choice, tape.symbols, x, last, ranks[last], states[last], last - first)
    names = leaders.names()
    picks = [dict(code=exchange_code(s, tape.dates[-1]), name=names[s], score=score,
                  r20=float(x["r20"][last, tape.symbols.index(s)]))
             for s, score in zip(plan.names, scores, strict=True)]
    fields = ("width", "etf_total", "amount_5_60", "ret60", "promotion", "broken_rate", "height", "lianban")
    state = dict(states[last])
    state.update({k: float(market.iloc[last][k]) for k in fields})
    state.update(exposure=curve[-1]["exposure"], target=plan.risk)
    state["reason"] = (
        f"收盘后目标为 {plan.risk:.1%}，模拟持仓 {state['exposure']:.1%}。"
        + ("已达目标，次日暂停补仓。" if state["exposure"] >= plan.risk else "下个开盘按缺口和限额分批模拟补仓。")
        + f"本批计划持有 {plan.h} 个交易日，实际期限受减仓规则和成交限制影响。"
    )
    payload = dict(as_of=tape.dates[-1], market=state, choice=choice, curve=curve,
                   picks=picks, stages=reports, **leaders.build(tape, x, last))
    if noon:
        payload["intraday"] = leaders.intraday(tape, x, noon)
    return payload


def run(out, dest, noon):
    if dest.exists():
        raise FileExistsError(f"请指定新目录 {dest}")
    book = json.loads((DOCS / "v6-results.json").read_bytes())
    tape, x, market, _, token = read_panel(out)
    if token != book["panel"] or tape.dates[-1] != book["as_of"]:
        raise ValueError("面板版本不符")
    bounds = stages(tape)
    start, cut = bounds["selection"]
    original = baseline(out / "top3.csv", tape.dates, start, book["hashes"]["top3.csv"])
    plans, states, ranks = schedule(tape, x, market, original, start, cut, start)
    train, initial = evaluate_stage(tape, market, plans, bounds["selection"])
    choice = lock_choice(train)
    if not choice:
        raise ValueError("没有动态方案通过选择期约束")
    dest.mkdir(parents=True)
    lock = dict(panel=token, choice=choice, selection=train, end=tape.dates[cut],
                industry=fingerprint(leaders.INDUSTRIES), noon=fingerprint(noon) if noon else None)
    write_json(dest / "v7-selection.json", lock)
    later, extra, r = schedule(tape, x, market, original, cut, len(tape.dates), start)
    states.update(extra)
    ranks.update(r)
    for k in plans:
        plans[k].update(later[k])

    reports, tests, hashes = {}, {}, {}
    for stage, window in bounds.items():
        report, runs = (train, initial) if stage == "selection" else evaluate_stage(tape, market, plans, window)
        reports[stage] = report
        tests[stage] = {k: paired(runs[choice], runs[k]) for k in ("base", "fixed")}
        for field in ("daily", "events", "trades"):
            name = f"{stage}-{field}.csv"
            hashes[name] = save_rows(dest / name, [
                dict(model=k, **row) for k, result in runs.items() for row in getattr(result, field)
            ])
        if stage == "continuous":
            full = runs
        print(stage, choice, runs[choice].stats["net_return"], report["benchmark"]["net_return"])
    hashes["signals.csv"] = save_rows(dest / "signals.csv", [
        dict(model=k, signal=tape.dates[i], rank=n, symbol=s, h=p.h, target=p.risk, trim=p.trim,
             bull=states[i]["bull"], short=states[i]["short"], style=states[i]["style"])
        for k, seq in plans.items() if k != "base" for i, p in seq.items()
        for n, s in enumerate(p.names, 1)
    ])
    shifts = rotation_check(tape, x, plans, states, ranks, bounds, choice)
    data = dashboard(tape, x, market, plans, states, ranks, choice, reports, full, start, noon)
    write_json(dest / "v7-dashboard.json", data)
    write_json(dest / "v7-checks.json", dict(paired=tests, rotation=shifts, hashes=hashes,
                                             snapshot=fingerprint(dest / "v7-dashboard.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    cli.add_argument("--noon", type=Path, help="可选双源午间行情，只用于看板")
    run(**vars(cli.parse_args()))
