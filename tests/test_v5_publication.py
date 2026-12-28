import json
from pathlib import Path

import pytest


def test_public_snapshot_matches_frozen_choices_and_recomputed_drawdown():
    from research.publication import published, verify

    snapshot = published()
    assert len(snapshot["history"]) == 725
    assert snapshot["history"][0]["date"] == "2023-12-29"
    assert snapshot["history"][-1]["date"] == "2026-12-28"
    assert len(snapshot["styles"]["months"]) == 36
    assert len(snapshot["structure"]) == 8
    assert snapshot["world"]["wave"]["version"] == "202611"
    assert set(snapshot["world"]["correlation"]) >= {"HSI", "SPX", "IXIC", "SMI", "KOSPI"}
    assert all(
        len(day["picks"]) == 3 and all(len(p) == 3 for p in day["picks"].values())
        for day in snapshot["history"]
    )
    snapshot["curves"]["validation"]["legacy"]["base"][-1] += 100
    with pytest.raises(ValueError):
        verify(snapshot)


def test_research_page_runs_offline_and_separates_live_mode():
    from app import app

    client = app.test_client()
    assert 'href="/research"' in client.get("/").get_data(as_text=True)
    res = client.get("/research")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    for phrase in ("2026-12-28", "三只", "最大回撤", "连板", "缠论", "康波", "波浪", "海外", "历史"):
        assert phrase in html
    assert "/api/screen" not in html


def test_export_needs_no_network(tmp_path):
    from research.publication import render_offline, published

    path = tmp_path / "report.html"
    render_offline(published(), path)
    html = path.read_text(encoding="utf8")
    assert 'src="' not in html and 'rel="stylesheet"' not in html
    assert 'href="/"' not in html
    assert "market@35" in html and 'id="curve"' in html


def test_documented_lock_key_and_all_metrics():
    root = Path(__file__).resolve().parents[1]
    md = (root / "README.md").read_text(encoding="utf8")
    cfg = json.loads((root / "docs/v5-results.json").read_text(encoding="utf8"))
    for name in (
        "v4.1.0",
        "v4.2.0",
        "v4.3.0",
        "v4.4.0",
        "v4.5.0",
        "v4.6.0",
        "v4.7.0",
        "v5.0.0",
        "康德拉季耶夫",
        "波浪",
        "缠论",
        "跳空",
        "过户费",
        "涨跌停",
        "T+1",
        "Spearman",
        "置信",
        "三笔",
    ):
        assert name in md
    for stage in ("continuous", "validation"):
        for model in cfg["stages"][stage]["models"].values():
            for metric in ("net_return", "trade_win", "day_win", "max_drawdown"):
                assert f"{abs(model['base'][metric]):.2%}" in md
