"""Exercise the web and offline portfolio boundaries without fetching vendor data."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from flask import render_template

from app import app
from research import rotation


@pytest.fixture
def portfolio():
    account = dict(id="research", label="行业轮动", net_return=.2, max_drawdown=.10,
                   avg_exposure=.67, stress=.14, excess=-.02, trades=9)
    stage = dict(first="2026-01-05", last="2026-01-06", accounts=[
        account, dict(account, id="fixed", label="固定 75%", net_return=.22, excess=0)
    ], benchmark=dict(net_return=.10, max_drawdown=.19))
    core = dict(id="core", label="核心仓", weight=.75, nav=900000, exposure=.60, target=.80, h=20,
                picks=[dict(name="测试股票", code="000001", industry="银行", score=83.5, sector=None)])
    point = dict(date="2026-01-05", nav=1, fixed=1, benchmark=1, core=0, satellite=0)
    return dict(as_of="2026-01-06", choice="research", qualified=False,
                market=dict(bull=35, short=66, mode="震荡", style="趋势", pressure=False),
                sleeves=[core, dict(core, id="satellite", label="卫星仓", weight=.25, nav=300000,
                                    exposure=.12, target=.5, picks=[])],
                sectors=[dict(name="银行", score=86, r5=.05, r20=.1, breadth=.65, count=8)],
                stages=dict.fromkeys(("selection", "validation", "continuous"), stage),
                curve=[point, dict(point, date="2026-01-06", nav=1.20, fixed=1.22, benchmark=1.10,
                                   core=.60, satellite=.12)])


@pytest.fixture
def path(monkeypatch, tmp_path):
    file = tmp_path / "v8-dashboard.json"
    monkeypatch.setitem(app.config, "PORTFOLIO_PATH", file)
    return file


def test_home_and_previous_study_point_to_new_live_page():
    for target in ["/", "/adaptive"]:
        assert 'href="/portfolio"' in app.test_client().get(target).get_data(as_text=True)


def test_portfolio_reports_sleeve_denominators_and_unsuccessful_challenge(portfolio, path):
    path.write_text(json.dumps(portfolio), encoding="utf8")
    response = app.test_client().get("/portfolio")
    assert response.status_code == 200
    html = response.get_data(as_text=True).split('<script id="data"')[0]
    for part in ("测试股票", "震荡", "行业轮动", "卫星仓", "暂无候选", "未全面胜出",
                 "72.00%", "80.00%", "12.00%", "-2.00", "2026-01-06"):
        assert part in html


@pytest.mark.parametrize("bad", [
    lambda d: d.clear(),
    lambda d: d.update(choice="absent"),
    lambda d: d.update(qualified="false"),
    lambda d: d["stages"].update(selection=None),
    lambda d: d["stages"]["validation"]["accounts"].pop(),
    lambda d: d["curve"][0].update(fixed=float("nan")),
    lambda d: d["curve"].append(None),
    lambda d: d["sleeves"][1].update(id="core"),
    lambda d: d["sleeves"][0]["picks"][0].update(score=None),
    lambda d: d["sectors"][0].update(r5=None),
])
def test_bad_publication_does_not_break_live_board(portfolio, path, bad):
    bad(portfolio)
    path.write_text(json.dumps(portfolio), encoding="utf8")
    resp = app.test_client().get("/portfolio")
    assert resp.status_code == 503
    html = resp.get_data(as_text=True)
    assert "v8-dashboard.json" in html and "刷新" in html


def test_industry_effect_and_pressure_rules_are_explained_only_for_applicable_strategy(portfolio, path):
    path.write_text(json.dumps(portfolio), encoding="utf8")
    assert "90% 低波动分" not in app.test_client().get("/portfolio").get_data(as_text=True)
    portfolio["choice"] = "sector_cautious"
    portfolio["stages"]["selection"]["accounts"][0]["id"] = "sector_cautious"
    path.write_text(json.dumps(portfolio), encoding="utf8")
    html = app.test_client().get("/portfolio").get_data(as_text=True)
    for part in ("90% 低波动分", "10% 行业分", "压力日降至 50%", "中上协", "申万", "60 秒"):
        assert part in html


def test_compare_uses_correct_return_and_drawdown_for_each_period(portfolio, path):
    stage = portfolio["stages"]["validation"]
    actual, fixed = stage["accounts"]
    portfolio["stages"]["validation"] = dict(stage, accounts=[
        dict(actual, net_return=-.013, max_drawdown=.08, excess=-.023),
        dict(fixed, net_return=.01, max_drawdown=.093)
    ])
    path.write_text(json.dumps(portfolio), encoding="utf8")
    html = app.test_client().get("/portfolio").get_data(as_text=True)
    comparison = html.split('<section id="results">')[1].split('<div class="panel plot">')[0]
    for value in ("-1.30%", "+1.00%", "少 1.30 个百分点", "-2.30 个百分点", "+20.00%", "+22.00%", "持平"):
        assert value in comparison


def test_offline_is_self_contained_and_safely_serializes_vendor_names(portfolio):
    special = "</script><script>alert(9)</script>"
    portfolio["sleeves"][0]["picks"][0]["name"] = special
    static = Path(app.static_folder)
    with app.test_request_context("/"):
        html = render_template("portfolio.html", data=portfolio, offline=True,
                               live_data=dict(source=special), style=(static / "portfolio.css").read_text(encoding="utf8"),
                               script=(static / "portfolio.js").read_text(encoding="utf8"))
    assert special not in html
    assert "离线" in html and 'src="/static/' not in html and 'href="/static/' not in html


def test_live_route_disallows_browser_cache_and_preserves_stale_flag(monkeypatch):
    stale = dict(ok=True, stale=True, session="午休", as_of="2026-01-05 11:30:00",
                 refresh_seconds=60, message="近期行情不可用")
    monkeypatch.setattr(rotation, "live", SimpleNamespace(snapshot=lambda: stale), raising=False)
    response = app.test_client().get("/api/live")
    assert response.status_code == 200
    assert response.cache_control.no_store and response.json["stale"]
    assert response.json["as_of"] == "2026-01-05 11:30:00"


def test_live_route_rejects_unusable_payloads(monkeypatch):
    def failed():
        raise TimeoutError("private provider diagnostics")
    for method in [failed, lambda: {"ok": False, "stale": True, "message": "行情不可用"},
                   lambda: {"ok": True, "index": {"last": float("nan")}}]:
        monkeypatch.setattr(rotation, "live", SimpleNamespace(snapshot=method), raising=False)
        response = app.test_client().get("/api/live")
        assert response.status_code == 503
        assert response.cache_control.no_store and response.json["ok"] is False
        assert "private provider" not in response.get_data(as_text=True)
