"""Exercise published allocation data and the downloadable offline view without market calls."""
import json

import pytest

import app as web


@pytest.fixture
def publication(tmp_path, monkeypatch):
    file = tmp_path / "v9-dashboard.json"
    monkeypatch.setitem(web.app.config, "ALLOCATION_PATH", file)
    return file


@pytest.fixture
def allocation():
    account = dict(id="dual", label="动态组合试验", net_return=.25, max_drawdown=.09,
                   avg_exposure=.60, stress=.12, stress_dd=.14, days=2, final=1250000,
                   fees=1722.09, slippage=918, round=1,
                   yearly={"2026": dict(net_return=.25, max_drawdown=.09)})
    point = dict(date="2026-01-05", nav=1, fixed=1, v8=1, benchmark=1, drawdown=0,
                 core=0, trend=0, short=0, etf=0)
    core = dict(id="core", label="核心仓", exposure=.42, target=.50, h=60, picks=[
        dict(name="样本银行", code="600001", industry="银行", score=83, sector=None)])
    return dict(as_of="2026-01-07", choice="dual", qualified=False, rotation_wins=1,
                market=dict(bull=31, short=66, mode="震荡", style="趋势", pressure=False),
                rules=dict(exit="持满 5 日开始检查。", allocation="卖款隔日可用。", style="短线退潮则减仓。"),
                accounts=[dict(account, id="fixed", label="固定目标 75%", round=0,
                               net_return=.22, max_drawdown=.085, final=1220000,
                               yearly={"2026": dict(net_return=.22, max_drawdown=.085)}),
                          dict(account, id="v8", label="双仓", round=0), account],
                curve=[point, dict(point, date="2026-01-06", nav=.91, fixed=.915, v8=.91, drawdown=.09),
                       dict(point, date="2026-01-07", nav=1.25, fixed=1.22, v8=1.25,
                            core=.42, trend=.14, short=.08)],
                sleeves=[core, dict(core, id="trend", label="趋势仓", h=20, exposure=.14, target=.12),
                         dict(core, id="short", label="短线仓", h=3, exposure=.08, target=0, picks=[]),
                         dict(core, id="etf", label="ETF 底仓", h=0, exposure=0, target=0, picks=[])],
                exits=[dict(label="趋势转弱", count=17, value=27092.16)],
                sectors=[dict(name="银行", score=80.8, r5=.05, r20=.07, breadth=.6, count=8)])


def test_new_research_is_reachable_without_replacing_portfolio():
    client = web.app.test_client()
    for url in ("/", "/portfolio", "/adaptive", "/rotation", "/research"):
        assert 'href="/allocation"' in client.get(url).get_data(as_text=True)
    assert 'href="/portfolio"' in client.get("/").get_data(as_text=True)


def test_returns_do_not_hide_larger_drawdown(allocation, publication):
    publication.write_text(json.dumps(allocation), encoding="utf8")
    page = web.app.test_client().get("/allocation")
    assert page.status_code == 200
    html = page.get_data(as_text=True).split('<script id="data"')[0]
    for part in ("动态组合试验", "2026-01-07", "+25.00%", "+22.00%", "多 0.50 个百分点",
                 "高 3.00 个百分点", "未同时达标", "1 / 4", "14.00%", "36.00%", "50.00%",
                 "趋势转弱", "27,092.16", "样本银行", "510300", "12.00%", "高滑点"):
        assert part in html


def test_zero_exit_days_and_positive_result(allocation, publication):
    allocation.update(exits=[], qualified=True)
    allocation["accounts"][2]["max_drawdown"] = .08
    publication.write_text(json.dumps(allocation), encoding="utf8")
    html = web.app.test_client().get("/allocation").get_data(as_text=True)
    assert "少 0.50 个百分点" in html and "两项均达标" in html
    assert "暂无提前退出记录" in html


def test_zero_target_candidates_are_watch_only_and_exit_rules_are_visible(allocation, publication):
    allocation["sleeves"][2]["picks"] = [
        dict(name="短线样本", code="000777", industry="软件", score=91, sector=68)]
    publication.write_text(json.dumps(allocation), encoding="utf8")
    html = web.app.test_client().get("/allocation").get_data(as_text=True).split('<script id="data"')[0]
    assert "仅观察" in html.split("短线样本")[1].split("</tr>")[0]
    for marker in ("卖款隔日可用", "短线退潮则减仓", "持满 5 日开始检查"):
        assert marker in html


def test_etf_balance_distinguishes_receivables_from_cash(allocation, publication):
    allocation["sleeves"][-1].update(target=.1, exposure=.08)
    allocation["curve"][-1]["etf"] = .08
    publication.write_text(json.dumps(allocation), encoding="utf8")
    page = web.app.test_client().get("/allocation")
    html = page.get_data(as_text=True).split('<script id="data"')[0]
    assert "现金及应收" in html and "28.00%" in html
    assert "卖出净回款" in html


@pytest.mark.parametrize("bad", [
    lambda d: d.clear(),
    lambda d: d.update(choice="absent"),
    lambda d: d.update(rotation_wins=5),
    lambda d: d.update(qualified="true"),
    lambda d: d.update(qualified=True),
    lambda d: d.update(rules=None),
    lambda d: d["curve"][0].update(date="2026-01-07"),
    lambda d: d["curve"][1].update(benchmark=0),
    lambda d: d["curve"][1].update(core=1.01),
    lambda d: d["curve"][1].update(drawdown=-.09),
    lambda d: d["curve"][0].update(nav=float("inf")),
    lambda d: d["curve"].pop(),
    lambda d: d["accounts"].pop(0),
    lambda d: d["accounts"][0].update(id="v8"),
    lambda d: d["accounts"][-1].update(yearly=None),
    lambda d: d["sleeves"][-1].update(id="short"),
    lambda d: d["sleeves"][0].update(target=.95),
    lambda d: d["sleeves"][0]["picks"][0].update(score=None),
    lambda d: d["exits"][0].update(value=False),
])
def test_corrupt_snapshot_keeps_live_available_and_blocks_export(allocation, publication, bad):
    bad(allocation)
    publication.write_text(json.dumps(allocation), encoding="utf8")
    client = web.app.test_client()
    response = client.get("/allocation")
    assert response.status_code == 503
    assert "v9-dashboard.json" in response.get_data(as_text=True)
    assert 'id="refresh"' in response.get_data(as_text=True)
    assert client.get("/allocation/export").status_code == 503


def test_offline_report_is_self_contained_and_escapes_names(allocation, publication, tmp_path):
    special = "</script><script>alert(1)</script>"
    allocation["sleeves"][0]["picks"][0]["name"] = special
    publication.write_text(json.dumps(allocation), encoding="utf8")
    download = web.app.test_client().get("/allocation/export")
    assert download.status_code == 200
    assert "attachment;" in download.headers["Content-Disposition"]
    file = tmp_path / "report.html"
    web.export_allocation(file)
    html = file.read_text(encoding="utf8")
    assert html == download.get_data(as_text=True)
    assert "离线" in html and "动态组合试验" in html
    assert special not in html and 'id="refresh"' not in html
    assert 'href="/' not in html and 'src="/' not in html
