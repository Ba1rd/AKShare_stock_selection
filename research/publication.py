"""历史研究的只读视图。网页和离线 HTML 使用同一模板与数据校验。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from jinja2 import Environment, FileSystemLoader

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SNAPSHOT = DOCS / "v5-snapshot.json"
MODELS = ("legacy", "market@35", "full@35")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def account_files(out):
    names = [out / k for k in ("selection.json", "results.json", "top3.csv", "environment.csv")]
    for stage in ("selection", "validation", "continuous"):
        for model in MODELS:
            for name in ("base", "moderate", "cautious", "zero", "stress"):
                for log in ("daily", "trades", "events"):
                    names.append(out / stage / model / name / (log + ".csv"))
    return names


def bind_accounts(out):
    files = {
        path.relative_to(out).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in account_files(out)
    }
    (out / "accounts.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf8", newline="\n")


def verify_accounts(out):
    hashes = read(out / "accounts.json")
    files = account_files(out)
    for path in files:
        key = path.relative_to(out).as_posix()
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != hashes.get(key):
            raise ValueError(f"回测文件缺失或与本次输出不符 {key}")
    return files


def digest(snapshot):
    data = {k: v for k, v in snapshot.items() if k != "checksum"}
    return sha256(
        json.dumps(
            data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def verify(snapshot):
    if snapshot.get("checksum") != digest(snapshot):
        raise ValueError("快照与回测结果的完整性校验失败")
    data = snapshot["results"]
    history = snapshot["history"]
    dates = [d["date"] for d in history]
    if (
        data["key"] != snapshot["key"]
        or dates != sorted(set(dates))
        or data["stages"]["continuous"]["models"]["legacy"]["base"]["days"] != len(dates) - 1
    ):
        raise ValueError("研究日期或选择期记录不一致")
    for row in history:
        picks = row["picks"]
        if set(picks) != set(MODELS) or any(
            len(names) != 3 or len(set(names)) != 3 or any(len(s) != 6 or not s.isdigit() for s in names)
            for names in picks.values()
        ):
            raise ValueError("每日前三名异常")
    for stage, info in data["stages"].items():
        curves = snapshot["curves"][stage]
        n = dates.index(info["last"]) - dates.index(info["first"]) + 1
        if (
            len(curves["index"]) != n
            or abs(curves["index"][-1] - 1 - info["benchmark"]["net_return"]) > 1e-7
        ):
            raise ValueError("基准收益未对齐")
        for model in MODELS:
            for name, stats in info["models"][model].items():
                nav = [stats["initial"], *curves[model][name]]
                peak = nav[0]
                worst = wins = 0
                for prev, current in zip(nav, nav[1:]):
                    peak = max(peak, current)
                    worst = max(worst, 1 - current / peak)
                    wins += current > prev
                if (
                    len(nav) != n + 1
                    or n != stats["days"]
                    or nav[-1] != stats["final"]
                    or abs(nav[-1] / nav[0] - 1 - stats["net_return"]) > 1e-10
                    or abs(worst - stats["max_drawdown"]) > 1e-10
                    or wins / n != stats["day_win"]
                ):
                    raise ValueError("净值曲线与报告不一致")


def published():
    snap = read(SNAPSHOT)
    lock = read(DOCS / "v5-selection.json")
    snap["results"] = read(DOCS / "v5-results.json")
    if lock["key"] != snap["key"] or lock["choices"] != snap["results"]["choices"]:
        raise ValueError("锁定记录不符")
    verify(snap)
    return snap


def build(out):
    import pandas as pd

    verify_accounts(out)
    results = read(out / "results.json")
    lock = read(out / "selection.json")
    if lock["key"] != results["key"] or results["choices"] != lock["choices"]:
        raise ValueError("锁定记录不符")
    env = pd.read_csv(out / "environment.csv", index_col="date")
    cols = [
        "state",
        "bull",
        "bear",
        "width",
        "amount_ratio",
        "amount_5_60",
        "liquidity",
        "persistent",
        "board",
        "concentration",
        "tech_count",
        "style",
    ]
    base = env[cols].join(
        pd.read_csv(out / "structure" / "000300.csv", index_col="date")[["chan", "elliott"]]
    )
    picks = pd.read_csv(out / "top3.csv", dtype={"code": str}).sort_values("rank")
    names = picks.groupby(["signal", "model"]).code.agg(list).to_dict()
    history = json.loads(base.reset_index().to_json(orient="records", double_precision=6))
    for day in history:
        day["picks"] = {m: names[day["date"], m] for m in MODELS}
    curves = {}
    for stage, section in results["stages"].items():
        dates = env.loc[section["first"] : section["last"]].index
        prior = env.index.get_loc(section["first"]) - 1
        lines = {"index": (env.loc[dates].index_close / env.index_close.iloc[prior]).round(9).tolist()}
        for model, scenarios in section["models"].items():
            lines[model] = {}
            for name in scenarios:
                path = out / stage / model / name
                daily = pd.read_csv(path / "daily.csv", index_col="date")
                if not daily.index.equals(dates):
                    raise ValueError("逐日账本与交易日不一致")
                lines[model][name] = daily.nav.round(2).tolist()
        curves[stage] = lines
    snapshot = dict(
        key=results["key"],
        history=history,
        curves=curves,
        styles=read(out / "styles.json"),
        world=read(out / "international.json"),
        structure=read(out / "structure.json"),
        results=results,
        as_of=env.index[-1],
        version="5.0.0",
    )
    snapshot["checksum"] = digest(snapshot)
    verify(snapshot)
    return snapshot


def compact(path, snap):
    """保留计算指标、选股代码和组合净值，完整交易流水只在本地。"""
    verify(snap)
    view = {k: v for k, v in snap.items() if k != "results"}
    view["world"] = dict(
        snap["world"], correlation={k: v for k, v in snap["world"]["correlation"].items() if k != "NKY"}
    )
    view["checksum"] = digest({**view, "results": snap["results"]})
    # 按交易日和情景换行，便于版本差异核对。
    body = json.dumps(view, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    body = body.replace('},{"date":', '},\n{"date":').replace('],"market@35":{', '],\n"market@35":{')
    path.write_text(body + "\n", encoding="utf8", newline="\n")


def render_offline(data, path):
    verify(data)
    env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=True)
    page = env.get_template("research.html").render(
        data=data,
        offline=True,
        css=(ROOT / "static" / "research.css").read_text(encoding="utf8"),
        script=(ROOT / "static" / "research.js").read_text(encoding="utf8"),
    )
    path.write_text(page, encoding="utf8", newline="\n")


def bundle(out, path):
    from .feeds import REFERENCES, read_universe, checked
    from .breadth import TECH

    files = verify_accounts(out)
    files += [
        out / name
        for name in (
            "accounts.json",
            "observations.csv",
            "correlations.csv",
            "international.json",
            "phase.csv",
            "structure.json",
            "styles.json",
        )
    ]
    symbols = read_universe().symbol.tolist()
    tables = [out / "structure" / f"{code}.csv" for code in (*REFERENCES, *TECH)]
    tables.extend(out / "scores" / f"{code}.csv" for code in symbols)
    for file in tables:
        checked(file)
    files.extend(tables)
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=7) as z:
        hashes = {}

        def put(name, source):
            payload = source.read_bytes()
            z.writestr(name, payload)
            hashes[name] = sha256(payload).hexdigest()

        for item in files:
            put(item.relative_to(out).as_posix(), item)
        put("universe-v5.csv", DOCS / "universe-v5.csv")
        put("README.md", ROOT / "README.md")
        put("v5-protocol.md", DOCS / "v5-protocol.md")
        for folder, names in [
            ("prices", [*symbols, *REFERENCES]),
            ("raw", symbols),
            ("scores", symbols),
            ("tech", TECH),
        ]:
            for code in names:
                item = out / folder / f"{code}.json"
                put("fingerprints/" + item.relative_to(out).as_posix(), item)
        z.writestr("SHA256SUMS.txt", "".join(f"{h}  {k}\n" for k, h in hashes.items()))
    with ZipFile(path) as z:
        if z.testzip() or any(sha256(z.read(k)).hexdigest() != v for k, v in hashes.items()):
            raise ValueError("明细包校验失败")
    print("明细文件", len(hashes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("output/v5"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    data = build(args.out)
    if args.snapshot:
        compact(args.snapshot, data)
    if args.html:
        render_offline(data, args.html)
    if args.zip:
        bundle(args.out, args.zip)
