"""将校验过的原始账户压缩成网页数据。离线报告和 Flask 共用一套模板和数据。"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from flask import render_template
import pandas as pd

from research.feeds import AS_OF, MEMBERS, exchange_code
from research.rotation.panel import digest
from research.rotation.policy import VARIANTS
from research.rotation.training import SERIES, NET
from research.rotation.ranking import BASE, ALTERNATES, count_ties
from research.rotation.universe import ROOT, read_pool
from research.scoring import MODELS
from study_data import DOCS, fingerprint, write_json

PROJECT = DOCS.parent
STAGES = ("selection", "validation", "continuous")
KEYS = (
    *MODELS,
    *SERIES,
    *VARIANTS,
    "quant",
    "quant_xgb",
    "fixed_xgb",
    "blind_xgb",
    "no_volume",
    "matched",
    "matched_quant",
)
ARTIFACTS = (
    "top3.csv",
    *(
        f"{stage}/{k}-{file}.csv"
        for stage in STAGES
        for k in KEYS
        for file in ("cohorts", "events", "daily", "trades")
    ),
)
DIAG = (
    "diagnostic/decisions.csv",
    *(
        f"diagnostic/{stage}-{label}.csv"
        for stage in STAGES
        for label in (
            "daily",
            "events",
            "trades",
            "cohorts",
            "net2-3-daily",
            "net2-3-events",
            "net2-3-trades",
            "net3-2-daily",
            "net3-2-events",
            "net3-2-trades",
        )
    ),
)
RANK_FILES = (
    "ranking/orders.csv",
    *(
        f"ranking/{stage}-{k}-{mode}-{kind}.csv"
        for stage in STAGES
        for k in BASE
        for mode in ALTERNATES
        for kind in ("daily", "events", "trades")
    ),
)
RELEASE = (
    "v6-ranking.md",
    "v6-ranking.json",
    "v6-diagnostics.md",
    "v6-diagnostics.json",
    "v6-results.json",
    "v6-selection.json",
    "v6-snapshot.json",
    "v6-audit.json",
    "universe-v6.csv",
    "v6-input-map.csv",
    "v6-risk-events.csv",
    "v6-retiring.csv",
    "v6-protocol.md",
)
BUNDLE = (
    "selection.json",
    "results.json",
    "training.json",
    "ablation.json",
    "audit.json",
    "crosscheck.json",
)
COLUMNS = [
    "date",
    "index_close",
    "ma20",
    "ma60",
    "ma120",
    "ret60",
    "width",
    "available",
    "amount",
    "amount_ratio",
    "amount_5_60",
    "persistent",
    "limit_up",
    "touched",
    "lianban",
    "height",
    "broken_rate",
    "promotion",
    "sigma",
    "drawdown",
    "pressure",
    "style_spread",
    "510050",
    "510300",
    "510500",
    "512100",
    "etf_vote",
    "trend_vote",
    "width_vote",
    "quant_state",
    "relay",
    "state",
    "active",
]


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ensure(ok, message="账户文件不一致"):
    if not ok:
        raise ValueError(message)


def inputs_ok(out, book):
    hashes = book["hashes"]
    ensure(set(hashes) == set(ARTIFACTS), "明细文件清单不完整")
    for path in ARTIFACTS:
        if not (out / path).is_file() or hashes[path] != fingerprint(out / path):
            raise ValueError(f"{path} 校验失败")


def verify_clock(days, asof):
    ensure(
        len(days) >= 2 and days[0] == MEMBERS and days[-1] == asof and days == sorted(set(days)),
        "信号边界或日历不完整",
    )


def pack_plan(picks, signal, next_day):
    ensure(
        [int(r["rank"]) for r in picks] == [1, 2, 3] and len(set(r["symbol"] for r in picks)) == 3,
        "前三名数量、去重或排名错误",
    )
    first = picks[0]
    h = int(first["h"])
    risk = float(first["risk"])
    key = first["scorer"]
    ensure(
        h in (2, 3, 20, 60)
        and 0 <= risk <= 1
        and key in (*MODELS, *SERIES, "blind2", "blind3", "blind20", "blind60"),
        "评分来源异常",
    )
    packed = []
    for row in picks:
        s = row["symbol"]
        ensure(
            len(s) == 6
            and s.isdigit()
            and row["code"] == exchange_code(s, signal)
            and row["signal"] == signal
            and (row["planned_buy"] or None) == next_day
            and int(row["h"]) == h
            and float(row["risk"]) == risk
            and row["scorer"] == key
            and math.isfinite(float(row["score"])),
            "信号时间、分数或股票错误",
        )
        packed.append(
            [
                s,
                round(float(row["score"]), 8),
                int(row["board_tier"]),
                int(row["trend_tier"]),
                int(row["streak"]),
            ]
        )
    return [h, round(risk, 8), key, packed]


def compact_day(today, cohort, buys, closed, plan, index, i, previous, peak):
    """信号日 i 的订单在 i+1 执行。输出 i+1 账户和 i 对应的最终平仓状态。"""
    d = today["date"]
    signal = today["signal"]
    nav = float(today["nav"])
    exposure = float(today["exposure"])
    dd = float(today["drawdown"])
    ensure(
        nav > 0
        and index[d] == i + 1
        and index[signal] == i
        and cohort["signal"] == signal
        and d == cohort["planned_buy"]
        and int(today["h"]) == plan[0]
        and abs(float(today["multiplier"]) - plan[1]) < 1e-7
        and 0 <= exposure <= 1
        and abs(nav - float(today["cash"]) - float(today["marked"])) < 0.001
        and abs(exposure - float(today["marked"]) / nav) < 1e-9
        and abs(float(today["daily_return"]) - (nav / previous - 1)) < 1e-10
        and abs(dd - (1 - nav / max(nav, peak))) < 1e-10,
        "信号日、净值或回撤无法还原",
    )
    orders = []
    bought = 0
    sold = 0
    for rank, pick in enumerate(plan[3], 1):
        s = pick[0]
        e = buys.get(s)
        qty = 0
        reason = "watch" if plan[1] == 0 else "cash"
        net = exit_idx = None
        if e:
            ensure(e["date"] == d and int(float(e["rank"])) == rank and plan[1] > 0)
            reason = e["reason"]
            qty = int(e["shares"])
            ensure((reason == "filled") == (qty > 0))
            bought += int(qty > 0)
        if s in closed:
            t = closed[s]
            exit_idx = index[t["sell"]]
            ensure(
                qty
                and t["buy"] == d
                and qty == int(t["shares"])
                and exit_idx > i + 1
                and exit_idx - i == int(t["held"])
                and (int(t["held"]) >= plan[0] or t["reason"] == "delisted"),
                "平仓时间或股数错误",
            )
            net = round(float(t["return"]), 8)
            if t["reason"] == "delisted":
                reason = "writeoff"
            sold += 1
        orders.append([reason, qty, net, exit_idx])
    complete = bought > 0 and bought == sold
    ensure(
        len(buys) == int(cohort["attempts"])
        and len(buys) in (0, 3)
        and sold == len(closed)
        and int(cohort["bought"]) == bought
        and int(cohort["sold"]) == sold
        and (cohort["completed"] == "True") == complete
        and bool(cohort["return"]) == complete,
        "按日成交与结算状态不一致",
    )
    group = None
    if complete:
        group = float(cohort["return"])
        ensure(abs(group - (float(cohort["credit"]) / float(cohort["debit"]) - 1)) < 1e-10)
    return [nav, round(exposure, 7), round(dd, 8), round(group, 8) if complete else None, orders]


def build_days(out, stage, key, stats, plans, index, start, stop):
    def load(what):
        return rows(out / stage / f"{key}-{what}.csv")

    orders = defaultdict(dict)
    trades = defaultdict(dict)
    for e in load("events"):
        if e["side"] == "buy":
            ensure(e["symbol"] not in orders[e["signal"]])
            orders[e["signal"]][e["symbol"]] = e
    for t in load("trades"):
        ensure(t["symbol"] not in trades[t["signal"]] and index[t["sell"]] <= stop)
        trades[t["signal"]][t["symbol"]] = t
    previous = peak = stats["initial"]
    days = load("daily")
    groups = load("cohorts")
    ensure(len(days) == len(groups) == stats["days"] == stop - start)
    packed = []
    for n, (day, group) in enumerate(zip(days, groups, strict=True), start):
        s = day["signal"]
        record = compact_day(
            day, group, orders.pop(s, {}), trades.pop(s, {}), plans[n], index, n, previous, peak
        )
        packed.append(record)
        previous = record[0]
        peak = max(peak, previous)
    ensure(
        not orders
        and not trades
        and previous == stats["final"]
        and abs(previous / stats["initial"] - 1 - stats["net_return"]) < 1e-10
        and abs(max(d[2] for d in packed) - stats["max_drawdown"]) < 1e-7
    )
    return packed


def build_series(out, book, markets):
    days = [v["date"] for v in markets]
    verify_clock(days, book["as_of"])
    index = {k: i for i, k in enumerate(days)}
    batches = defaultdict(list)
    for row in rows(out / "top3.csv"):
        batches[(row["model"], row["signal"])].append(row)
    plans = {}
    for k in KEYS:
        plans[k] = [
            pack_plan(batches.pop((k, d), []), d, days[n + 1] if n + 1 < len(days) else None)
            for n, d in enumerate(days)
        ]
    ensure(not batches, "计划超出研究范围")
    stages = book["stages"]
    for stage in STAGES:
        summary = stages[stage]
        first = index[summary["first"]] - 1
        last = index[summary["last"]]
        ensure(0 <= first < last and set(summary["accounts"]) == set(KEYS))
        summary["start"] = first
        summary["stop"] = last
        for key, stats in summary["accounts"].items():
            stats["daily"] = build_days(out, stage, key, stats, plans[key], index, first, last)
    ensure(
        stages["continuous"]["start"] == stages["selection"]["start"] == 0
        and stages["continuous"]["stop"] == stages["validation"]["stop"] == len(days) - 1
        and stages["selection"]["stop"] == stages["validation"]["start"]
    )
    return dict(
        version=book["version"],
        as_of=book["as_of"],
        choice=book["choice"],
        stages=stages,
        market=markets,
        plans=plans,
    )


def market_records(out):
    frame = pd.read_csv(out / "panel" / "market.csv", usecols=COLUMNS)
    frame = frame.loc[frame.date >= MEMBERS]
    return json.loads(frame.to_json(orient="records", force_ascii=False, double_precision=10))


def format_public(path, obj):
    blob = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(blob + b"\n")
    tmp.replace(path)


def checked_page(docs=DOCS):
    manifest = read(docs / "v6-release.json")
    ensure(set(manifest) == set(RELEASE), "发布清单不全")
    for f in RELEASE:
        ensure((docs / f).is_file() and fingerprint(docs / f) == manifest[f], f"{f} 已变动，需重建报告")
    data = read(docs / "v6-snapshot.json")
    verify_clock([m["date"] for m in data["market"]], AS_OF)
    return data


def check_links(book, lock, panel, base, controlled, audit):
    ensure(book["choice"] == lock["choice"] and book["selection"] == lock["key"], "锁定规则不一致")
    ensure(book["panel"] == audit["panel"] == digest(panel) and audit["symbols"] == 2150, "核验记录不符")
    ensure(book["training"] == digest(base) and book["ablation"] == digest(controlled), "月度训练记录不符")
    ensure(set(book["checks"]) == set(MODELS), "需要原始 200 股的逐日对照")
    positions = (len(panel["dates"]) - panel["dates"].index(MEMBERS)) * 3
    for info in book["checks"].values():
        ensure(
            info["changed_days"] == 0
            and info["max_abs_nav_change"] == 0
            and info["positions"] == positions,
            "与 v5 旧池账本不符",
        )
    for k, values in lock["stats"].items():
        actual = book["stages"]["selection"]["accounts"][k]
        ensure(all(actual[tag] == v for tag, v in values.items()), "选择成绩与锁不符")


def diagnostic_ok(out, book, extra):
    ensure(
        extra.get("post_hoc") is True
        and book["panel"] == extra["panel"]
        and book["selection"] == extra["selection"],
        "追加诊断与主比较不符",
    )
    ensure(set(extra["hashes"]) == set(DIAG), "追加诊断缺文件")
    for stage in STAGES:
        base = book["stages"][stage]["accounts"]["quant_xgb"]
        ensure(all(base[k] == v for k, v in extra["stages"][stage]["base"].items()), "多维账户对照不一致")
    for p in DIAG:
        ensure((out / p).is_file() and fingerprint(out / p) == extra["hashes"][p], "追加诊断文件指纹不符")


def ranking_ok(out, book, data):
    extra = read(out / "ranking.json")
    ensure(
        extra.get("post_hoc") is True
        and extra["reference"] == fingerprint(out / "results.json")
        and all(extra[k] == book[k] for k in ("panel", "training", "selection")),
        "同分诊断与主比较不符",
    )
    ensure(set(extra["hashes"]) == set(RANK_FILES), "同分记录缺文件")
    for f in RANK_FILES:
        ensure(fingerprint(out / f) == extra["hashes"][f], "同分诊断指纹不符")
    dates = [m["date"] for m in data["market"]]
    by_key = defaultdict(list)
    for r in rows(out / "ranking/orders.csv"):
        k = r["model"]
        i = len(by_key[k])
        ensure(k in BASE and i < len(dates) and dates[i] == r["signal"], "同分日历不符")
        h, risk, _, picks = data["plans"][k][i]
        ensure(
            [s[0] for s in picks] == [r[f"base{j}"] for j in (1, 2, 3)]
            and int(r["h"]) == h
            and abs(float(r["risk"]) - risk) < 1.0e-7,
            "同分名单不符",
        )
        by_key[k].append(
            dict(
                pool=int(r["pool"]),
                lost=int(r["lost"]),
                risk=float(r["risk"]),
                flat=r["flat"] == "True",
                ridge_lost=int(r["ridge_lost"]),
            )
        )
    for k in BASE:
        ensure(len(by_key[k]) == len(dates), "同分记录不全")
        for stage in STAGES:
            src = data["stages"][stage]
            info = extra["stages"][stage][k]
            base = book["stages"][stage]["accounts"][k]
            ensure(all(base[j] == v for j, v in info["base"].items()), "同分诊断的原账户有误")
            ensure(count_ties(by_key[k], src["start"], src["stop"]) == info["counts"], "同分统计不符")
    data["ranking"] = extra["stages"]
    data["ties"] = {k: [[a["pool"], a["lost"]] for a in by_key[k]] for k in NET}


def build(out):
    from research.rotation.training import align_training, load_batch, signature

    book = read(out / "results.json")
    ensure(book["version"] == "v6.0.0" and book["as_of"] == AS_OF and set(book["stages"]) == set(STAGES))
    inputs_ok(out, book)
    panel = read(out / "panel/index.json")
    ensure(panel["symbols"] == read_pool().symbol.tolist(), "研究股票池已变")
    ensure(
        panel["market"] == fingerprint(out / "panel/market.csv")
        and panel["retirement"] == fingerprint(DOCS / "v6-retiring.csv"),
        "市场文件或整理日期不符",
    )
    audit = read(out / "audit.json")
    cross = read(out / "crosscheck.json")
    ensure(
        audit["crosscheck"] == cross
        and cross["mapping"] == fingerprint(DOCS / "v6-input-map.csv")
        and cross["events"] == fingerprint(DOCS / "v6-risk-events.csv"),
        "行情核验依据已变",
    )
    main = read(out / "training.json")
    other = read(out / "ablation.json")
    lock = read(out / "selection.json")
    check_links(book, lock, panel, main, other, audit)
    diagnostic_ok(out, book, read(out / "diagnostics.json"))
    align_training(main, other)
    factors = {}
    for reg, blind in zip(main, other, strict=True):
        tag = reg["first"][:7]
        ensure(load_batch(out / "pred", tag, signature(book["panel"])) == reg, "系数/时间边界已变化")
        ensure(load_batch(out / "blind", tag, signature(book["panel"], True), True) == blind, "量能对照已变化")
        factors[tag] = {
            k.replace("net", "ic"): dict(
                weights=v["ic"]["weights"],
                days={f: v["ic"]["details"][f]["days"] for f in v["ic"]["weights"]},
            )
            for k, v in reg["models"].items()
            if "ic" in v
        }
    m = market_records(out)
    ensure(set(factors) == {r["date"][:7] for r in m} and len(main) == len(factors), "训练月份不全")
    data = build_series(out, book, m)
    ranking_ok(out, book, data)
    data.update(factors=factors, checks=book["checks"], symbols=len(panel["symbols"]))
    return data


def publish(out, docs=DOCS):
    ensure(
        all(
            fingerprint(out / f) == fingerprint(docs / ("v6-" + f))
            for f in ("results.json", "selection.json", "audit.json", "diagnostics.json", "ranking.json")
        ),
        "公开文件未与复算结果同步",
    )
    snapshot = build(out)
    format_public(docs / "v6-snapshot.json", snapshot)
    write_json(docs / "v6-release.json", {f: fingerprint(docs / f) for f in RELEASE})
    ensure(checked_page(docs) == snapshot, "数据往返校验失败")
    return snapshot


def render_offline(data, path):
    from flask import Flask

    app = Flask(__name__, template_folder=str(PROJECT / "templates"))
    with app.test_request_context():
        html = render_template(
            "rotation.html",
            data=data,
            offline=True,
            style=(PROJECT / "static/rotation.css").read_text(encoding="utf8"),
            script=(PROJECT / "static/rotation.js").read_text(encoding="utf8"),
        )
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(html, encoding="utf8", newline="\n")


def bundle(out, path):
    """明细包只放派生账户、模型、审计依据和原始文件指纹。"""
    path.parent.mkdir(exist_ok=True, parents=True)
    hashes = {}
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=7) as z:

        def put(name, file):
            content = file.read_bytes()
            hashes[name] = sha256(content).hexdigest()
            z.writestr(name, content)

        for f in (*BUNDLE, *ARTIFACTS, "diagnostics.json", *DIAG, "ranking.json", *RANK_FILES):
            put(f, out / f)
        put("README.md", PROJECT / "README.md")
        for f in (*RELEASE, "v6-release.json"):
            put("docs/" + f, DOCS / f)
        put("daily-market.csv", out / "panel/market.csv")
        put("fingerprints/panel.json", out / "panel/index.json")
        for folder in ("pred", "blind"):
            for metadata in read(out / ("training.json" if folder == "pred" else "ablation.json")):
                for name, info in metadata["models"].items():
                    model = folder + "/" + metadata["first"][:7] + "-" + name + ".ubj"
                    ensure(fingerprint(out / model) == info["sha256"], "月度模型指纹不同")
                    put(model, out / model)
        z.writestr("SHA256SUMS.txt", "".join(f"{h}  {k}\n" for k, h in hashes.items()))
    with ZipFile(path) as z:
        ensure(
            z.testzip() is None and all(sha256(z.read(f)).hexdigest() == v for f, v in hashes.items()),
            "明细包校验失败",
        )
    print("已核对", len(hashes), "个文件")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--publish", action="store_true", help="验证本地全量产物并写入版本快照")
    cli.add_argument("--html", type=Path)
    cli.add_argument("--zip", type=Path)
    args = cli.parse_args()
    data = publish(args.out) if args.publish else checked_page()
    if args.html:
        render_offline(data, args.html)
    if args.zip:
        if not args.publish:
            ensure(build(args.out) == data, "明细和已发布结果不同")
        bundle(args.out, args.zip)
