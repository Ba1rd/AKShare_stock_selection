"""Local-only AKShare screener. Neither market data nor selections are persisted on disk."""
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime
from threading import Lock
from time import monotonic
from uuid import uuid4
from zoneinfo import ZoneInfo

from flask import Flask, jsonify, render_template, request
from pandas import DataFrame

from evaluate_predictor import SnapshotEvaluation
from market import (SUPPORTED_PREFIXES, demo_history, fetch_daily, fetch_quotes,
                    latest_close_date, validate_symbol)
from predictor import Predictor
from ranking import summarize_ranking

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=8192, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
# A single pool bounds vendor traffic even when several browser tabs refresh at once.
workers = ThreadPoolExecutor(max_workers=3)
evaluators = ThreadPoolExecutor(max_workers=3)
SCREEN_TTL = 300
SNAPSHOT_LIMIT = 64


@dataclass
class Snapshot:
    key: tuple[str, str, str]  # symbol, YYYYMMDD, mode
    features: DataFrame
    row: dict
    expires: float | None
    evaluation: SnapshotEvaluation = field(default_factory=SnapshotEvaluation)

    def evaluate(self, periods):
        return self.evaluation.run(self.features, periods)


snapshots: OrderedDict[str, Snapshot] = OrderedDict()
in_flight: dict[tuple[str, str, str], Future] = {}
snapshot_lock = Lock()


def get_snapshot(token):
    # Expiry affects screening only. Evaluation needs the original model input.
    with snapshot_lock:
        return snapshots.get(token)


@app.get("/")
def index():
    return render_template("index.html", last_close=latest_close_date().isoformat(),
                           prefixes=SUPPORTED_PREFIXES)


def analyze(symbol, end, mode):
    load = demo_history if mode == "demo" else fetch_daily
    raw = load(symbol, end_date=end)
    predictor = Predictor()
    features = predictor.add_features(raw)
    if features.empty or features.iloc[-1]["date"] != raw.iloc[-1]["date"]:
        raise ValueError("最新一日特征不足，请检查行情或更换截止日")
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
               score=score, samples=int(features["target_up_next"].count()),
               bars=bars.to_dict(orient="records"), cached=False,
               fetched_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
    return row, features


def _load_snapshot(key):
    try:
        row, features = analyze(*key)
        reusable = not row["stale"] and row["basis"] != "后复权"
        expires = monotonic() + SCREEN_TTL if reusable else None
        with snapshot_lock:
            snapshots[row["id"]] = Snapshot(key, features, row, expires)
            if len(snapshots) > SNAPSHOT_LIMIT:
                snapshots.popitem(last=False)
        return row
    finally:
        with snapshot_lock:
            del in_flight[key]


def _screen_future(key, refresh):
    # Share pending work before submission so duplicates do not occupy worker slots.
    with snapshot_lock:
        if key in in_flight:
            return in_flight[key]
        # Only the newest snapshot for a key can be reused, even if refresh fails.
        for snapshot in reversed(snapshots.values()):
            if snapshot.key != key:
                continue
            if not refresh and snapshot.expires is not None and monotonic() < snapshot.expires:
                # A partial cache hit must survive the new symbols in this scan.
                snapshots.move_to_end(snapshot.row["id"])
                hit = Future()
                hit.set_result(dict(snapshot.row, cached=True))
                return hit
            snapshot.expires = None
            break
        in_flight[key] = workers.submit(_load_snapshot, key)
        return in_flight[key]


@app.post("/api/screen")
def screen():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or data.get("mode") not in ("live", "demo"):
        return jsonify(error="请选择真实行情或离线演示"), 400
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

    futures = {s: _screen_future((s, end.strftime("%Y%m%d"), data["mode"]), refresh)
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
    return jsonify(mode=data["mode"], rows=rows, errors=errors)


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
    if (len({s.key[1:] for s in pool}) != 1 or len({s.key[0] for s in pool}) != len(pool)
            or any(s.row["stale"] for s in pool)):
        return jsonify(error="需要同一模式和截止日下的完整行情，请刷新后重试"), 400

    jobs = {s.key[0]: evaluators.submit(s.evaluate, periods) for s in pool}
    histories = {symbol: job.result()["records"] for symbol, job in jobs.items()}
    return jsonify(summarize_ranking(histories, top_k))


if __name__ == "__main__":
    import argparse
    import webbrowser
    from waitress import serve

    parser = argparse.ArgumentParser(description="本地 AKShare 选股器")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="自动打开浏览器")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"AKShare 选股器  {url}  按 Ctrl+C 停止", flush=True)
    if args.open:
        webbrowser.open(url)
    serve(app, host="127.0.0.1", port=args.port)
