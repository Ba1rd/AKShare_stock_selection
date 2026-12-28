"""Local-only AKShare screener. Neither market data nor selections are persisted on disk."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from threading import Lock
from uuid import uuid4

from flask import Flask, jsonify, render_template, request

from evaluate_predictor import walk_forward
from market import (SUPPORTED_PREFIXES, demo_history, fetch_daily, fetch_quotes,
                    latest_close_date, validate_symbol)
from predictor import Predictor

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=8192, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
# A single pool bounds vendor traffic even when several browser tabs refresh at once.
workers = ThreadPoolExecutor(max_workers=3)
snapshots = OrderedDict()
snapshot_lock = Lock()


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
    token = uuid4().hex
    # Evaluation must see the exact input snapshot that produced the selected score.
    with snapshot_lock:
        snapshots[token] = features
        if len(snapshots) > 64:
            snapshots.popitem(last=False)
    return dict(id=token, symbol=symbol, source=quotes.attrs.get("source", "AKShare"),
                model_source=raw.attrs.get("source", "AKShare"),
                basis=basis, stale=bool(raw.attrs.get("stale", False)),
                date=bars.iloc[-1]["date"], close=close, change=close / previous - 1,
                score=score, samples=int(features["target_up_next"].count()),
                bars=bars.to_dict(orient="records"))


@app.post("/api/screen")
def screen():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or data.get("mode") not in ("live", "demo"):
        return jsonify(error="请选择真实行情或离线演示"), 400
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

    futures = {s: workers.submit(analyze, s, end.strftime("%Y%m%d"), data["mode"])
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


@app.post("/api/evaluate")
def evaluate():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("id"), str):
        return jsonify(error="请先选择一只股票"), 400
    with snapshot_lock:
        features = snapshots.get(data["id"])
    if features is None:
        return jsonify(error="行情快照已过期，请重新筛选"), 404
    return jsonify(walk_forward(features, periods=20))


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
