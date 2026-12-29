"""The workbench, v7 dashboard and standalone report share a dated snapshot."""
import json
import re
from pathlib import Path

import pytest
from flask import render_template

from app import app


@pytest.fixture
def snapshot():
    market = dict(bull=24.5, mode="偏熊", short=73.5, style="防守", target=0,
                  exposure=.135, pressure=True, width=.26, etf_total=-5, amount_5_60=.92,
                  ret60=-.11, promotion=.14, broken_rate=.28, height=3, lianban=1,
                  reason="压力日暂停开仓。")
    stages = {}
    curve = []
    for index, period in enumerate(("selection", "validation", "continuous")):
        day = f"2025-04-0{index+1}"
        account = dict(id="model", label="防守方案", net_return=.06-index*.02,
                       max_drawdown=.12, avg_exposure=.23, stress=-.001, trades=53)
        stages[period] = dict(first=day, last=day, accounts=[account],
                              benchmark=dict(net_return=.01, max_drawdown=.09))
        curve.append(dict(date=day, nav=1+.01*index, benchmark=1+.005*index,
                          exposure=.135, target=0, bull=24.5, short=73.5))
    sectors = [dict(name="测试行业", score=91.4, count=8, r5=.034, r20=-.056, breadth=.75,
                    leader="样本甲")]
    leaders = [dict(name="样本乙", code="000123", industry="测试行业", streak=3,
                    r1=.1, r5=.31)]
    return dict(as_of="2025-04-03", market=market, sectors=sectors, leaders=leaders, coverage=1,
                source="研究快照", picks=[dict(name="样本丙", code="000009", score=72.4, r20=-.01)],
                choice="model", stages=stages, curve=curve)


@pytest.fixture
def path(tmp_path, monkeypatch):
    target = tmp_path / "v7-dashboard.json"
    monkeypatch.setitem(app.config, "ADAPTIVE_PATH", target)
    return target


def test_home_summary_is_dated_and_distinguishes_style_from_heat(path, snapshot):
    path.write_text(json.dumps(snapshot), encoding="utf8")
    home = app.test_client().get("/").get_data(as_text=True)
    summary = re.search(r'<a [^>]*href="/adaptive".*?</a>', home, re.S)
    assert summary
    for text in ("2025-04-03", "24.5", "73.5", "偏熊", "防守", "0%"):
        assert text in summary[0]


def test_adaptive_renders_snapshot_and_zero_target_without_scripts(path, snapshot):
    snapshot["source"] = "</script><script>alert(1)</script>"
    path.write_text(json.dumps(snapshot), encoding="utf8")
    response = app.test_client().get("/adaptive")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert snapshot["source"] not in html
    assert "测试行业" in html and "000123" in html and "样本丙" in html
    assert "0%" in html and "13.5%" in html and "防守" in html
    assert "2025-04-03" in html and "防守方案" in html
    assert json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)[1]) == snapshot


@pytest.mark.parametrize("bad", [None, "{", "{}", '{"market":null}'])
def test_missing_or_broken_snapshot_preserves_the_screener(path, bad):
    if bad is not None:
        path.write_text(bad, encoding="utf8")
    client = app.test_client()
    assert client.get("/").status_code == 200
    page = client.get("/adaptive")
    assert page.status_code == 503
    assert "v7-dashboard.json" in page.get_data(as_text=True)


@pytest.mark.parametrize("break_data", [
    pytest.param(lambda d: d.pop("choice"), id="missing-choice"),
    pytest.param(lambda d: d.update(choice="absent"), id="unlisted-choice"),
    pytest.param(lambda d: d["stages"].update(validation=None), id="missing-stage"),
    pytest.param(lambda d: d["stages"]["continuous"].update(accounts=[]), id="no-accounts"),
    pytest.param(lambda d: d.update(intraday={"date": None}), id="bad-intraday"),
    pytest.param(lambda d: d.update(curve=[None]), id="null-point"),
    pytest.param(lambda d: d["curve"][0].update(nav="bad"), id="bad-nav"),
    pytest.param(lambda d: d["market"].update(bull=float("nan")), id="not-a-number"),
    pytest.param(lambda d: d["market"].pop("height"), id="missing-height"),
    pytest.param(lambda d: d["market"].pop("lianban"), id="missing-count"),
    pytest.param(lambda d: d["market"].pop("pressure"), id="missing-pressure"),
    pytest.param(lambda d: d["market"].update(pressure="false"), id="invalid-pressure"),
    pytest.param(lambda d: d["leaders"][0].update(r1=float("inf")), id="infinite-return"),
])
def test_broken_nested_snapshot_does_not_publish_a_signal(path, snapshot, break_data):
    break_data(snapshot)
    path.write_text(json.dumps(snapshot), encoding="utf8")
    client = app.test_client()
    assert client.get("/adaptive").status_code == 503
    home = client.get("/")
    assert home.status_code == 200 and 'href="/adaptive"' not in home.get_data(as_text=True)


def test_standalone_has_no_server_dependency(snapshot):
    static = Path(app.static_folder)
    with app.app_context():
        html = render_template("adaptive.html", data=snapshot, offline=True,
                               style=(static / "adaptive.css").read_text(encoding="utf8"),
                               script=(static / "adaptive.js").read_text(encoding="utf8"))
    assert "000123" in html and "2025-04-03" in html
    assert "/static/" not in html and 'href="/' not in html and 'src="http' not in html
