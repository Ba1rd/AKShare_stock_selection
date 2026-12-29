"""Local-only AKShare screener. Neither market data nor selections are persisted on disk."""
import json
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4
from zoneinfo import ZoneInfo

from flask import Flask, jsonify, render_template, request
from pandas import DataFrame

from evaluate_predictor import SnapshotEvaluation
from market import (SUPPORTED_PREFIXES, demo_history, fetch_daily, fetch_quotes,
                    latest_close_date, load_context, validate_symbol)
from predictor import DEFAULT_MODEL, MODEL_NAMES, Predictor
from signals import describe
from ranking import summarize_ranking

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=8192, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
app.config["ADAPTIVE_PATH"] = Path(app.root_path) / "docs" / "v7-dashboard.json"
app.config["PORTFOLIO_PATH"] = Path(app.root_path) / "docs" / "v8-dashboard.json"
app.config["ALLOCATION_PATH"] = Path(app.root_path) / "docs" / "v9-dashboard.json"
# A single pool bounds vendor traffic even when several browser tabs refresh at once.
workers = ThreadPoolExecutor(max_workers=3)
evaluators = ThreadPoolExecutor(max_workers=3)
SCREEN_TTL = 300
SNAPSHOT_LIMIT = 64


@dataclass
class Snapshot:
    key: tuple[str, str, str]  # symbol, YYYYMMDD, mode
    model: str
    reference_id: str
    features: DataFrame
    row: dict
    expires: float | None
    evaluation: SnapshotEvaluation = field(default_factory=SnapshotEvaluation)

    def evaluate(self, periods):
        return self.evaluation.run(self.features, periods)


snapshots: OrderedDict[str, Snapshot] = OrderedDict()
in_flight: dict[tuple, Future] = {}
references: OrderedDict[tuple, Future] = OrderedDict()
snapshot_lock = Lock()


def _load_reference(end, mode):
    data = load_context(end, mode)
    expires = monotonic() + SCREEN_TTL if not data.attrs.get("issues") else 0
    return uuid4().hex, data, expires


def reference_for(end, mode, refresh):
    """一批股票共用同一时点的指数和基金。延迟、缺失和失败均不缓存为成功。"""
    key = end, mode
    with snapshot_lock:
        future = references.get(key)
        if future is not None and future.done():
            if refresh or future.exception() or monotonic() >= future.result()[2]:
                future = None
        if future is None:
            references[key] = future = workers.submit(_load_reference, end, mode)
            if len(references) > 8:
                references.popitem(last=False)
        references.move_to_end(key)
    return future.result()[:2]


def get_snapshot(token):
    # Expiry affects screening only. Evaluation needs the original model input.
    with snapshot_lock:
        return snapshots.get(token)


def _snapshot_number(raw):
    # JSON.parse in the offline dashboard rejects NaN and Infinity.
    value = float(raw)
    if not isfinite(value):
        raise ValueError("无效的快照数值")
    return value


def fields(obj, text=(), numbers=()):
    return (isinstance(obj, dict)
            and all(isinstance(obj.get(k), str) and obj[k] for k in text)
            and all(type(obj.get(k)) in (float, int) for k in numbers))


def rows(items, *args):
    return isinstance(items, list) and all(fields(row, *args) for row in items)


def _valid_portfolio(data):
    if not (fields(data, ("as_of", "choice")) and isinstance(data.get("qualified"), bool)
            and fields(data["market"], ("mode", "style"), ("bull", "short"))
            and isinstance(data["market"].get("pressure"), bool)
            and rows(data["curve"], ("date",), ("nav", "fixed", "benchmark", "core", "satellite"))
            and data["curve"] and data["curve"][-1]["date"] == data["as_of"]
            and rows(data["sectors"], ("name",), ("score", "r5", "r20", "breadth", "count"))
            and rows(data["sleeves"], ("id", "label"), ("weight", "nav", "exposure", "target", "h"))
            and sorted(s["id"] for s in data["sleeves"]) == ["core", "satellite"]):
        return False
    for sleeve in data["sleeves"]:
        if (not rows(sleeve["picks"], ("name", "code", "industry"), ("score",))
                or any(p.get("sector") is not None and type(p["sector"]) not in (float, int)
                       for p in sleeve["picks"])):
            return False
    for key in ("selection", "validation", "continuous"):
        stage = data["stages"][key]
        if (not fields(stage, ("first", "last"))
                or not fields(stage["benchmark"], numbers=("net_return", "max_drawdown"))
                or not rows(stage["accounts"], ("id", "label"),
                            ("net_return", "max_drawdown", "avg_exposure", "stress", "excess", "trades"))):
            return False
        ids = [a["id"] for a in stage["accounts"]]
        if len(set(ids)) != len(ids) or "fixed" not in ids or data["choice"] not in ids:
            return False
    return True


@app.get("/portfolio")
def portfolio_page():
    try:
        data = json.loads(app.config["PORTFOLIO_PATH"].read_text(encoding="utf8"),
                          parse_constant=_snapshot_number, parse_float=_snapshot_number)
        if not _valid_portfolio(data):
            data = None
    except (OSError, ValueError, KeyError, TypeError):
        data = None
    # A failed publication must not prevent users from opening the live panel.
    return render_template("portfolio.html", data=data, offline=False), 200 if data else 503


def _valid_allocation(data):
    if not (fields(data, ("as_of", "choice")) and isinstance(data.get("qualified"), bool)
            and fields(data["rules"], ("exit", "allocation", "style"))
            and type(data["rotation_wins"]) is int and 0 <= data["rotation_wins"] <= 4
            and fields(data["market"], ("mode", "style"), ("bull", "short"))
            and isinstance(data["market"].get("pressure"), bool)
            and rows(data["curve"], ("date",),
                     ("nav", "fixed", "v8", "benchmark", "core", "trend", "short", "etf", "drawdown"))
            and len(data["curve"]) >= 2 and data["curve"][-1]["date"] == data["as_of"]
            and rows(data["exits"], ("label",), ("count", "value"))
            and rows(data["sectors"], ("name",), ("score", "r5", "r20", "breadth", "count"))
            and rows(data["sleeves"], ("id", "label"), ("exposure", "target", "h"))
            and sorted(s["id"] for s in data["sleeves"]) == ["core", "etf", "short", "trend"]
            and rows(data["accounts"], ("id", "label"),
                     ("round", "net_return", "max_drawdown", "avg_exposure", "stress", "stress_dd",
                      "days", "fees", "slippage", "final"))):
        return False
    previous = date.min
    for point in data["curve"]:
        day = date.fromisoformat(point["date"])
        weights = [point[key] for key in ("core", "trend", "short", "etf")]
        if (day <= previous or not 0 <= point["drawdown"] <= 1 or min(weights) < 0
                or sum(weights) > 1.000001 or min(point[k] for k in ("nav", "v8", "fixed", "benchmark")) <= 0):
            return False
        previous = day
    for key in ("exposure", "target"):
        weights = [s[key] for s in data["sleeves"]]
        if min(weights) < 0 or sum(weights) > 1.000001:
            return False
    for sleeve in data["sleeves"]:
        if (not rows(sleeve["picks"], ("name", "code", "industry"), ("score",))
                or any(p.get("sector") is not None and type(p["sector"]) not in (float, int)
                       for p in sleeve["picks"])):
            return False
    accounts = {a["id"]: a for a in data["accounts"]}
    if len(accounts) != len(data["accounts"]) or not {"fixed", "v8", data["choice"]} <= accounts.keys():
        return False
    model, fixed = accounts[data["choice"]], accounts["fixed"]
    if data["qualified"] != (model["net_return"] > fixed["net_return"]
                             and model["max_drawdown"] <= fixed["max_drawdown"]):
        return False
    for account in accounts.values():
        years = account["yearly"]
        if (not isinstance(years, dict) or not years or years.keys() != accounts["fixed"]["yearly"].keys()
                or not all(fields(y, numbers=("net_return", "max_drawdown")) for y in years.values())):
            return False
    return True


def _allocation_snapshot():
    try:
        data = json.loads(app.config["ALLOCATION_PATH"].read_text(encoding="utf8"),
                          parse_constant=_snapshot_number, parse_float=_snapshot_number)
        return data if _valid_allocation(data) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


@app.get("/allocation")
def allocation_page():
    data = _allocation_snapshot()
    return render_template("allocation.html", data=data, offline=False), 200 if data else 503


def _allocation_html(data, live_data):
    static = Path(app.static_folder)
    style = "\n".join((static / name).read_text(encoding="utf8") for name in ("portfolio.css", "allocation.css"))
    script = (static / "portfolio.js").read_text(encoding="utf8")
    return render_template("allocation.html", data=data, offline=True,
                           live_data=live_data, style=style, script=script)


def export_allocation(destination, live_data=None):
    """Write one self-contained report. No network requests are made during export."""
    data = _allocation_snapshot()
    if not data:
        raise ValueError("请检查 docs/v9-dashboard.json")
    with app.test_request_context("/allocation"):
        Path(destination).write_text(_allocation_html(data, live_data), encoding="utf8")


@app.get("/allocation/export")
def allocation_download():
    data = _allocation_snapshot()
    if not data:
        return "请检查 docs/v9-dashboard.json", 503
    response = app.response_class(_allocation_html(data, None), mimetype="text/html")
    response.headers["Content-Disposition"] = 'attachment; filename="allocation-v9.html"'
    return response


@app.get("/api/live")
def live_quotes():
    try:
        from research.rotation import live
        data = live.snapshot()
        response = app.response_class(json.dumps(data, allow_nan=False, ensure_ascii=False),
                                      status=200 if data["ok"] else 503, mimetype="application/json")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        response = jsonify(ok=False, stale=True, message="行情暂不可用，请稍后重试。")
        response.status_code = 503
    response.cache_control.no_store = True
    return response


def _valid_dashboard(data):
    def board(obj):
        return (rows(obj.get("sectors"), ("name", "leader"), ("score", "count", "r5", "r20", "breadth"))
                and rows(obj.get("leaders"), ("name", "code", "industry"), ("streak", "r1", "r5")))

    if not fields(data, ("as_of", "choice")) or not board(data):
        return False
    if "intraday" in data:
        preview = data["intraday"]
        if not fields(preview, ("date", "time"), ("count",)) or not board(preview):
            return False
    for key in ("selection", "validation", "continuous"):
        stage = data["stages"][key]
        if (not fields(stage, ("first", "last"))
                or not fields(stage.get("benchmark"), numbers=("net_return", "max_drawdown"))
                or not rows(stage.get("accounts"), ("id", "label"),
                            ("net_return", "max_drawdown", "avg_exposure", "trades", "stress"))
                or sum(a["id"] == data["choice"] for a in stage["accounts"]) != 1):
            return False
    market = data["market"]
    return (fields(market, ("mode", "style", "reason"),
                   ("bull", "short", "target", "exposure", "height", "lianban",
                    "ret60", "width", "etf_total", "amount_5_60"))
            and isinstance(market.get("pressure"), bool)
            and rows(data["picks"], ("name", "code"), ("score", "r20"))
            and rows(data["curve"], ("date",), ("nav", "benchmark", "bull", "short", "target", "exposure"))
            and bool(data["curve"]) and data["curve"][-1]["date"] == data["as_of"])


def _adaptive_snapshot():
    """Keep the independent screener available during a snapshot refresh."""
    try:
        data = json.loads(app.config["ADAPTIVE_PATH"].read_text(encoding="utf8"),
                          parse_constant=_snapshot_number, parse_float=_snapshot_number)
        return data if _valid_dashboard(data) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


@app.get("/")
def index():
    return render_template("index.html", last_close=latest_close_date().isoformat(),
                           adaptive=_adaptive_snapshot(),
                           prefixes=SUPPORTED_PREFIXES, models=MODEL_NAMES, default_model=DEFAULT_MODEL)


@app.get("/adaptive")
def adaptive_page():
    data = _adaptive_snapshot()
    return render_template("adaptive.html", data=data, offline=False), 200 if data else 503


@app.get("/rotation")
def rotation_page():
    from research.rotation.publish import checked_page
    return render_template("rotation.html", data=checked_page(), offline=False)


@app.get("/research")
def research_page():
    from research.publication import published
    return render_template("research.html", data=published(), offline=False)


def analyze(symbol, end, mode, model, context):
    load = demo_history if mode == "demo" else fetch_daily
    raw = load(symbol, end_date=end)
    predictor = Predictor.from_name(model)
    features = predictor.add_features(raw, context)
    if features.empty or features.iloc[-1]["date"] != raw.iloc[-1]["date"]:
        raise ValueError("最新一日特征不足，请检查行情或更换截止日")
    signals = describe(features)
    if not signals["issues"] and (signals["market"]["state"] == "未知"
                                  or any(f["score"] is None for f in signals["etfs"])):
        # 所有参考品种可能一起晚于个股更新。只淘汰本次引用的批次，保留并发刷新结果。
        day = raw.date.iloc[-1].date()
        signals["issues"] = [f"{day} 个股对应的参考行情不足"]
        with snapshot_lock:
            future = references.get((end, mode))
            if (future is not None and future.done() and not future.exception()
                    and future.result()[1] is context):
                del references[end, mode]
    if model.startswith(("market", "full")) and signals["market"]["state"] == "未知":
        raise ValueError("当日大盘参考行情不足，无法使用该模型")
    if model.startswith("full"):
        missing = [fund["symbol"] for fund in signals["etfs"] if fund["score"] is None]
        if missing:
            raise ValueError("当日 ETF 行情不足，无法使用全因子模型 " + "、".join(missing))
    predictor.fit(features)
    score = float(predictor.predict(features))
    quotes, basis = raw, "模拟"
    if mode == "live":
        try:
            quotes, basis = fetch_quotes(symbol, raw), "未复权"
        except RuntimeError:
            basis = "后复权"
    bars = quotes[["date", "open", "high", "low", "close", "volume"]].tail(140).copy()
    bars["date"] = bars["date"].dt.strftime("%Y-%m-%d")
    close, previous = float(bars.iloc[-1]["close"]), float(bars.iloc[-2]["close"])
    row = dict(id=uuid4().hex, symbol=symbol, source=quotes.attrs.get("source", "AKShare"),
               model_source=raw.attrs.get("source", "AKShare"), basis=basis,
               stale=bool(raw.attrs.get("stale") or quotes.attrs.get("stale")),
               date=bars.iloc[-1]["date"], close=close, change=close / previous - 1,
               score=score, samples=predictor.samples, model=model, signals=signals,
               bars=bars.to_dict(orient="records"), cached=False,
               fetched_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
    return row, features


def _load_snapshot(job, context):
    key, model, reference_id = job
    try:
        row, features = analyze(*key, model, context)
        reusable = not row["stale"] and row["basis"] != "后复权" and not row["signals"]["issues"]
        expires = monotonic() + SCREEN_TTL if reusable else None
        with snapshot_lock:
            snapshots[row["id"]] = Snapshot(key, model, reference_id, features, row, expires)
            if len(snapshots) > SNAPSHOT_LIMIT:
                snapshots.popitem(last=False)
        return row
    finally:
        with snapshot_lock:
            del in_flight[job]


def _screen_future(key, refresh, model, reference_id, context):
    job = key, model, reference_id
    # Share pending work before submission so duplicates do not occupy worker slots.
    with snapshot_lock:
        if job in in_flight:
            return in_flight[job]
        # Only the newest snapshot for a key can be reused, even if refresh fails.
        for snapshot in reversed(snapshots.values()):
            if (snapshot.key, snapshot.model, snapshot.reference_id) != job:
                continue
            if not refresh and snapshot.expires is not None and monotonic() < snapshot.expires:
                # A partial cache hit must survive the new symbols in this scan.
                snapshots.move_to_end(snapshot.row["id"])
                hit = Future()
                hit.set_result(dict(snapshot.row, cached=True))
                return hit
            snapshot.expires = None
            break
        in_flight[job] = workers.submit(_load_snapshot, job, context)
        return in_flight[job]


@app.post("/api/screen")
def screen():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or data.get("mode") not in ("live", "demo"):
        return jsonify(error="请选择真实行情或离线演示"), 400
    model = data.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or model not in MODEL_NAMES:
        return jsonify(error="未知的因子组合"), 400
    refresh = data.get("refresh", False)
    if not isinstance(refresh, bool):
        return jsonify(error="refresh 必须是布尔值"), 400
    symbols = data.get("symbols")
    if not isinstance(symbols, list) or not 1 <= len(symbols) <= 20:
        return jsonify(error="每次请选择 1 至 20 只股票"), 400
    try:
        end = date.fromisoformat(data.get("end"))
        if not date(2018, 1, 1) <= end <= latest_close_date():
            raise ValueError
    except (ValueError, TypeError):
        return jsonify(error="截止日须在 2018 年起至最近收盘日之间"), 400
    try:
        symbols = list(dict.fromkeys(validate_symbol(s) for s in symbols))
    except (ValueError, TypeError):
        return jsonify(error="请输入有效的六位 A 股代码"), 400

    cutoff, mode = end.strftime("%Y%m%d"), data["mode"]
    reference_id, context = reference_for(cutoff, mode, refresh)
    futures = {s: _screen_future((s, cutoff, mode), refresh, model, reference_id, context)
               for s in symbols}
    rows, errors = [], []
    for symbol, future in futures.items():
        try:
            rows.append(future.result())
        except (ValueError, RuntimeError) as exc:
            errors.append(dict(symbol=symbol, message=str(exc)))
        except Exception:
            app.logger.exception("Analysis failed for %s", symbol)
            errors.append(dict(symbol=symbol, message="分析失败，请检查数据源并重试"))
    rows.sort(key=lambda row: row["score"], reverse=True)
    return jsonify(mode=mode, model=model, rows=rows, errors=errors)


def valid_window(periods):
    return type(periods) is int and periods in (20, 60, 120)


@app.post("/api/evaluate")
def evaluate():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("id"), str):
        return jsonify(error="请先选择一只股票"), 400
    periods = data.get("periods", 20)
    if not valid_window(periods):
        return jsonify(error="验证窗口仅支持 20、60 或 120 日"), 400
    snapshot = get_snapshot(data["id"])
    if snapshot is None:
        return jsonify(error="行情快照已过期，请重新筛选"), 404
    return jsonify(evaluators.submit(snapshot.evaluate, periods).result())


@app.post("/api/ranking")
def ranking():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="请先筛选股票池"), 400
    ids, top_k, periods = data.get("ids"), data.get("top_k"), data.get("periods", 20)
    if (not isinstance(ids, list) or not 2 <= len(ids) <= 20
            or not all(isinstance(token, str) for token in ids)
            or len(set(ids)) != len(ids)):
        return jsonify(error="请选择 2 至 20 只不同的股票"), 400
    if type(top_k) is not int or not 1 <= top_k < len(ids):
        return jsonify(error="排名名额须小于股票池数量"), 400
    if not valid_window(periods):
        return jsonify(error="验证窗口仅支持 20、60 或 120 日"), 400
    pool = [get_snapshot(token) for token in ids]
    if any(item is None for item in pool):
        return jsonify(error="行情快照已过期，请重新筛选"), 404
    if (len({(s.key[1:], s.model, s.reference_id) for s in pool}) != 1
            or len({s.key[0] for s in pool}) != len(pool)
            or any(s.row["stale"] for s in pool)):
        return jsonify(error="需要同一模型、模式、截止日和参考批次的完整行情，请刷新后重试"), 400

    jobs = {s.key[0]: evaluators.submit(s.evaluate, periods) for s in pool}
    histories = {symbol: job.result()["records"] for symbol, job in jobs.items()}
    return jsonify(summarize_ranking(histories, top_k))


if __name__ == "__main__":
    import argparse
    import webbrowser
    from waitress import serve

    parser = argparse.ArgumentParser(description="本地 A 股量化研究台")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="自动打开浏览器")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"A 股量化研究台  {url}  按 Ctrl+C 停止", flush=True)
    if args.open:
        webbrowser.open(url)
    serve(app, host="127.0.0.1", port=args.port)
