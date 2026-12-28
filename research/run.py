"""v5 实验入口。先 selection 并保存锁，再在相同数据上运行 validate。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .broker import Bar, limits
from .publication import bind_accounts
from .feeds import AS_OF, MEMBERS, DEFAULT_DIR, checked, exchange_code, normalize_raw, read_universe
from .results import CUT, Panel, eligible, evaluate, legs, paired, period, ranking, selection
from .scoring import ENGINE, MODELS, bind_key
from study_data import INDEX, REFERENCES, write_json


def stock_rows(symbol, raw, scores, dates):
    t = normalize_raw(raw)
    if (
        not pd.DatetimeIndex(t.date).equals(dates)
        or not scores.date.is_unique
        or not scores.date.isin(dates).all()
        or not scores.date.is_monotonic_increasing
    ):
        raise ValueError(f"{symbol} 交易日未对齐")
    merged = t.merge(scores, on="date", how="left", validate="one_to_one")
    if ((merged.tradestatus == 1) & (merged.volume > 0) & (merged.isST == 0) & ~eligible(merged)).any():
        raise ValueError(f"{symbol} 正常交易日缺少有效评分")
    merged["symbol"] = symbol
    merged["date"] = merged.date.dt.strftime("%Y-%m-%d")
    tape = {}
    for row in merged.itertuples(index=False):
        lo, hi = limits(symbol, row.preclose, row.date, row.isST)
        if not (lo <= row.open <= hi and lo <= row.close <= hi):
            raise ValueError(f"{symbol} {row.date} 限价异常，核对特殊交易安排")
        tape[row.date, symbol] = Bar(
            row.open, row.close, row.preclose, row.volume, row.tradestatus, row.isST
        )
    return merged, tape


def load_panel(out, end=AS_OF):
    refs = {s: checked(out / "prices" / f"{s}.csv") for s in REFERENCES}
    hashes = [ref.attrs["sha256"] for ref in refs.values()]
    index = refs[INDEX].set_index("date").close.loc[MEMBERS:end]
    context = checked(out / "environment.csv").set_index("date").loc[MEMBERS:end]
    if (
        not context.index.equals(index.index)
        or not np.allclose(context.index_close, index)
        or index.index[0] != pd.Timestamp(MEMBERS)
        or index.index[-1] != pd.Timestamp(end)
    ):
        raise ValueError("大盘时点错位")
    days = index.index.strftime("%Y-%m-%d").tolist()
    tables, tape = [], {}
    for code in read_universe().symbol:
        bars = checked(out / "prices" / f"{code}.csv")
        raw = checked(out / "raw" / f"{code}.csv")
        scores = checked(out / "scores" / f"{code}.csv")
        if scores.attrs["input_key"] != bind_key(bars.attrs["sha256"], hashes, ENGINE):
            raise ValueError(f"{code} 评分绑定的模型或行情发生变化")
        data, prices = stock_rows(code, raw[raw.date <= end], scores[scores.date <= end], index.index)
        tables.append(data)
        tape.update(prices)
    return Panel(
        days,
        pd.concat(tables, ignore_index=True),
        tape,
        dict(zip(days, context.state)),
        dict(zip(days, index)),
    )


def freeze(path, lock):
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != lock:
            raise ValueError("已锁定的选择记录与当前输入不符，请使用新目录")
    else:
        write_json(path, lock)
    print("已锁定", lock["first"], lock["last"], lock["choices"])
    for m, results in lock["stats"].items():
        for k, v in results.items():
            print(m, k, round(v["net_return"], 5), round(v["max_drawdown"], 5))


def reference(sample):
    p = np.array([sample.benchmark[d] for d in sample.days])
    return dict(
        net_return=float(p[-1] / p[0] - 1),
        day_win=float((np.diff(p) > 0).mean()),
        max_drawdown=float((1 - p / np.maximum.accumulate(p)).max()),
    )


def save_top(out, panel):
    top = ranking(panel.table, panel.days)
    lookup = panel.table.set_index(["date", "symbol"])
    rows = []
    days = panel.days + [None, None]
    for i, day in enumerate(panel.days):
        for model in MODELS:
            for rank, name in enumerate(top[model][day], 1):
                rows.append(
                    dict(
                        signal=day,
                        model=model,
                        rank=rank,
                        symbol=name,
                        code=exchange_code(name, day),
                        score=lookup.at[(day, name), model],
                        state=panel.state[day],
                        planned_buy=days[i + 1],
                        planned_sell=days[i + 2],
                    )
                )
    pd.DataFrame(rows).to_csv(out / "top3.csv", index=False, encoding="utf-8-sig", lineterminator="\n")


def attribution(trades, states):
    data = {}
    for state in sorted(set(states.values())):
        sample = [t for t in trades if states[t["signal"]] == state]
        data[state] = dict(
            trades=len(sample),
            win=sum(t["pnl"] > 0 for t in sample) / len(sample) if sample else None,
            avg=float(np.mean([t["return"] for t in sample])) if sample else None,
            pnl=round(sum(t["pnl"] for t in sample), 2),
        )
    return data


def annual(daily, capital):
    years = {}
    prev = capital
    for year, group in pd.DataFrame(daily).groupby(lambda i: daily[i]["date"][:4]):
        nav = np.r_[prev, group.nav.to_numpy()]
        years[year] = dict(
            net_return=float(nav[-1] / prev - 1),
            day_win=float((np.diff(nav) > 0).mean()),
            max_drawdown=float((1 - nav / np.maximum.accumulate(nav)).max()),
        )
        prev = nav[-1]
    return years


def export(out, panel, runs, lock):
    save_top(out, panel)
    counts = panel.table[eligible(panel.table)].groupby("date").size()
    meta = dict(
        symbols=int(panel.table.symbol.nunique()),
        scores=int(counts.sum()),
        least=int(counts.min()),
        most=int(counts.max()),
        halted=int(panel.table.tradestatus.eq(0).sum()),
        risk_warning=int(panel.table.isST.eq(1).sum()),
    )
    result = dict(key=lock["key"], choices=lock["choices"], coverage=meta, stages={})
    for stage, models in runs.items():
        sample = period(panel, stage)
        info = dict(
            first=sample.days[1],
            last=sample.days[-1],
            benchmark=reference(sample),
            models={},
            paired={},
            by_state={},
            legs={},
            annual={},
        )
        result["stages"][stage] = info
        daily = {}
        for model, variants in models.items():
            stats = {}
            for name, run in variants.items():
                dest = out / stage / model / name
                dest.mkdir(parents=True, exist_ok=True)
                for log, rows in [("daily", run.daily), ("trades", run.trades), ("events", run.events)]:
                    pd.DataFrame(rows).to_csv(
                        dest / (log + ".csv"), index=False, encoding="utf-8-sig", lineterminator="\n"
                    )
                reasons = pd.Series([row["reason"] for row in run.events if row["reason"] != "filled"])
                stats[name] = dict(**run.stats, reasons=reasons.value_counts().to_dict())
            info["models"][model] = stats
            chosen = variants[lock["choices"][model]]
            info["by_state"][model] = attribution(chosen.trades, sample.state)
            info["legs"][model] = legs(chosen.trades, sample.tape)
            info["annual"][model] = annual(chosen.daily, chosen.stats["initial"])
            daily[model] = [d["daily_return"] for d in chosen.daily]
            print(
                stage,
                model,
                *(
                    round(chosen.stats[k] * 100, 3)
                    for k in ("net_return", "day_win", "max_drawdown", "avg_exposure")
                ),
            )
        for left, right in [(MODELS[1], MODELS[0]), (MODELS[2], MODELS[0]), (MODELS[1], MODELS[2])]:
            info["paired"][left + " minus " + right] = paired(daily[left], daily[right])
    write_json(out / "results.json", result)
    bind_accounts(out)
    return result


def validate(out, lock):
    panel = load_panel(out)
    runs = evaluate(panel, lock)
    export(out, panel, runs, lock)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["selection", "validate"])
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    out = args.out
    lock = out / "selection.json"
    if args.stage == "selection":
        freeze(lock, selection(load_panel(out, CUT)))
    else:
        validate(out, json.loads(lock.read_text(encoding="utf8")))


if __name__ == "__main__":
    main()
