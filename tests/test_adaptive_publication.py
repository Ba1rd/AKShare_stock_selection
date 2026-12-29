"""校验仓库内看板、择模和敏感性结果的一致性。"""
import json

import pytest

from app import app
from research.rotation.adaptive import LABELS, lock_choice
from study_data import DOCS, fingerprint


def test_dashboard_reports_frozen_account_and_trim_logic():
    deck = DOCS / "v7-dashboard.json"
    data = json.loads(deck.read_bytes())
    lock = json.loads((DOCS / "v7-selection.json").read_bytes())
    checks = json.loads((DOCS / "v7-checks.json").read_bytes())
    assert fingerprint(deck) == checks["snapshot"]
    assert fingerprint(DOCS / "v7-industries.csv") == lock["industry"]
    assert data["stages"]["selection"] == lock["selection"]
    assert data["choice"] == lock["choice"] == lock_choice(lock["selection"]) == "trim"
    curve = data["curve"]
    for stage, summary in data["stages"].items():
        accounts = {a["id"]: a for a in summary["accounts"]}
        assert accounts.keys() == LABELS.keys()
        shifts = [r for r in checks["rotation"] if r["stage"] == stage]
        assert [r["shift"] for r in shifts] == list(range(4))
        assert accounts["trim"]["net_return"] == shifts[0]["net_return"]
        if stage == "continuous":
            assert len(curve) == accounts["trim"]["days"] + 1
            assert curve[-1]["nav"] - 1 == pytest.approx(accounts["trim"]["net_return"])
            assert curve[-1]["benchmark"] - 1 == pytest.approx(summary["benchmark"]["net_return"])
            assert accounts["base"]["short_fills"] == 155
            assert accounts["trim"]["short_fills"] == 0
    assert curve[-1]["date"] == data["as_of"] < data["intraday"]["date"]
    html = app.test_client().get("/adaptive").get_data(as_text=True).split('id="market"')[0]
    assert "提前减仓" in html and "10 个百分点" in html and "只控制增仓" not in html
    assert "低波动" in html and "短线热度仅供观察" in html
    assert "计划持有" in data["market"]["reason"]
