import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.rotation.publish import (
    inputs_ok,
    pack_plan,
    compact_day,
    format_public,
    checked_page,
    verify_clock,
)


def order(s, rank):
    return dict(
        rank=str(rank),
        symbol=s,
        code=s,
        score=".02",
        board_tier="1",
        trend_tier="0",
        streak="0",
        planned_buy="2025-02-06",
        scorer="net2",
        h="2",
        risk=".3",
        signal="2025-02-05",
    )


def test_exactly_three_valid_picks_before_execution():
    picks = [order(s, i) for i, s in enumerate(("600001", "600002", "600003"), 1)]
    plan = pack_plan(picks, "2025-02-05", "2025-02-06")
    assert plan[0:3] == [2, 0.3, "net2"]
    assert plan[3][0][0] == "600001"
    for bad in (picks[:2], picks[::-1], [*picks[:2], order("600001", 3)]):
        with pytest.raises(ValueError):
            pack_plan(bad, "2025-02-05", "2025-02-06")
    with pytest.raises(ValueError):
        pack_plan(picks, "2025-02-05", None)
    picks[1]["score"] = "nan"
    with pytest.raises(ValueError):
        pack_plan(picks, "2025-02-05", "2025-02-06")


def test_cohort_orders_and_nav_do_not_leak():
    cohort = dict(
        signal="2025-02-05",
        planned_buy="2025-02-06",
        bought="2",
        sold="1",
        attempts="3",
        completed="False",
        debit="1000",
        credit="420",
        **{"return": ""},
    )
    today = dict(
        date="2025-02-06",
        signal="2025-02-05",
        nav="1000700",
        marked="700",
        cash="1000000",
        exposure=str(700 / 1000700),
        daily_return=str(0.0007),
        h="2",
        multiplier=".3",
        drawdown="0",
    )
    picks = [order(s, i) for i, s in enumerate(("600001", "600002", "600003"), 1)]
    events = {
        s["symbol"]: dict(date="2025-02-06", rank=s["rank"], reason="filled", shares="100") for s in picks
    }
    events["600003"].update(reason="limit_up", shares="0")
    closed = {
        "600001": dict(
            buy="2025-02-06",
            sell="2025-02-07",
            shares="100",
            held="2",
            reason="filled",
            **{"return": "-.1"},
        )
    }
    plan = pack_plan(picks, "2025-02-05", "2025-02-06")
    info = compact_day(
        today,
        cohort,
        events,
        closed,
        plan,
        {"2025-02-05": 0, "2025-02-06": 1, "2025-02-07": 2},
        0,
        1000000.0,
        1000000.0,
    )
    assert info[0] == 1000700 and info[3] is None
    assert info[4][0] == ["filled", 100, -0.1, 2]
    assert info[4][1] == ["filled", 100, None, None]
    assert info[4][2] == ["limit_up", 0, None, None]
    with pytest.raises(ValueError):
        compact_day(
            dict(today, nav="1011111"),
            cohort,
            events,
            closed,
            plan,
            {"2025-02-05": 0, "2025-02-06": 1, "2025-02-07": 2},
            0,
            1000000.0,
            1000000.0,
        )
    closed["600001"]["sell"] = "2025-02-06"
    with pytest.raises(ValueError):
        compact_day(
            today, cohort, events, closed, plan, {"2025-02-05": 0, "2025-02-06": 1}, 0, 1000000.0, 1000000.0
        )


def test_verify_clock_no_earlier_epoch():
    verify_clock(["2023-12-29", "2024-01-02", "2024-01-03"], "2024-01-03")
    for bad in (["2023-12-29", "2023-12-29"], ["2023-12-29", "2024-01-04"], ["2024-01-01", "2024-01-03"]):
        with pytest.raises(ValueError):
            verify_clock(bad, "2024-01-03")


def test_malformed_manifest_cant_bypass_integrity(tmp_path):
    with pytest.raises(ValueError):
        inputs_ok(tmp_path, dict(hashes={}))
    path = tmp_path / "test.json"
    format_public(path, {"label": "预览"})
    assert json.loads(path.read_bytes()) == {"label": "预览"}
    with pytest.raises(ValueError):
        format_public(path, {"label": float("nan")})
    assert json.loads(path.read_bytes()) == {"label": "预览"}


def test_report_refuses_changed_training_lock_or_legacy_control():
    from research.rotation.publish import check_links
    from research.rotation.panel import digest

    panel = dict(dates=["2023-12-29", "2024-01-02"])
    lock = dict(choice="defensive", key="locked", stats={"defensive": {"net_return": 0.1}})
    report = dict(
        choice="defensive",
        selection="locked",
        panel=digest(panel),
        training=digest([1]),
        ablation=digest([2]),
        checks={
            k: dict(changed_days=0, max_abs_nav_change=0.0, positions=6)
            for k in ("legacy", "market@35", "full@35")
        },
        stages={"selection": {"accounts": {"defensive": {"net_return": 0.1}}}},
    )
    audit = dict(panel=digest(panel), symbols=2150)
    check_links(report, lock, panel, [1], [2], audit)
    for bad in (
        dict(report, choice="standard"),
        dict(report, ablation="stale"),
        dict(report, training="bad"),
        dict(report, selection="changed"),
        dict(report, checks={}),
        dict(report, panel="old"),
    ):
        with pytest.raises(ValueError):
            check_links(bad, lock, panel, [1], [2], audit)
    report["checks"]["legacy"]["changed_days"] = 1
    with pytest.raises(ValueError):
        check_links(report, lock, panel, [1], [2], audit)


def test_published_files_must_match_manifest(tmp_path):
    from research.rotation.publish import RELEASE
    from study_data import fingerprint

    for name in RELEASE:
        (tmp_path / name).write_text("{}", encoding="utf8")
    manifest = {s: fingerprint(tmp_path / s) for s in RELEASE}
    format_public(tmp_path / "v6-release.json", manifest)
    (tmp_path / "v6-snapshot.json").write_text("[]", encoding="utf8")
    with pytest.raises(ValueError, match="snapshot"):
        checked_page(tmp_path)


def test_diagnostic_must_have_matching_base_and_order_log(tmp_path):
    from research.rotation.publish import diagnostic_ok, STAGES
    from study_data import fingerprint

    f = tmp_path / "diagnostic" / "decisions.csv"
    f.parent.mkdir()
    f.write_text("10", encoding="utf8")
    paths = ["diagnostic/decisions.csv"] + [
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
    ]
    for key in paths:
        (tmp_path / key).write_text("10", encoding="utf8")
    base = dict(
        panel="test",
        selection="choice",
        stages={s: dict(accounts={"quant_xgb": {"net_return": -0.3}}) for s in STAGES},
    )
    audit = dict(
        post_hoc=True,
        panel="test",
        selection="choice",
        stages={s: dict(base=dict(net_return=-0.3)) for s in STAGES},
        hashes={k: fingerprint(tmp_path / k) for k in paths},
    )
    diagnostic_ok(tmp_path, base, audit)
    with pytest.raises(ValueError):
        diagnostic_ok(tmp_path, base, dict(audit, post_hoc=False))
    f.write_text("11", encoding="utf8")
    with pytest.raises(ValueError):
        diagnostic_ok(tmp_path, base, audit)


def test_published_v6_links_all_dates_and_controls():
    page = checked_page()
    assert page["as_of"] == "2026-12-28"
    assert page["version"] == "v6.0.0"
    assert page["symbols"] == 2150
    assert page["choice"] == "defensive"
    assert len(page["market"]) == 725
    assert len(page["plans"]) == 22
    assert len(page["factors"]) == 37
    for plans in page["plans"].values():
        assert len(plans) == len(page["market"])
        assert all(len({row[0] for row in p[3]}) == 3 for p in plans)
    for a, b in [("quant_xgb", "fixed_xgb"), ("quant", "no_volume")]:
        for p, q in zip(page["plans"][a], page["plans"][b], strict=True):
            assert p[0] == q[0]
            assert p[3] == q[3]


def test_post_hoc_ranking_evidence_and_tie_flags_are_separate():
    page = checked_page()
    for stage, n in [("validation", 239), ("continuous", 724), ("selection", 485)]:
        subset = page["ranking"][stage]
        assert len(subset) == 7
        assert subset["net2"]["counts"]["days"] == n
        assert (
            subset["net2"]["base"]["net_return"] == page["stages"][stage]["accounts"]["net2"]["net_return"]
        )
    info = page["ranking"]["validation"]
    assert info["net2"]["counts"]["ties"] == 214
    assert info["net3"]["base"]["net_return"] > 0 > info["net3"]["reverse"]["stats"]["net_return"]
    assert page["ties"]["net20"][-1] == [16, 13]
    assert len(page["ties"]["net2"]) == 725
    assert set(page["ties"]) == {"all2", "net2", "net3", "net20", "net60"}


def test_factor_panel_distinguishes_each_rank_ic_window_from_xgb_history():
    factors = checked_page()["factors"]["2026-12"]
    assert set(factors) == {"ic2", "ic3", "ic20", "ic60"}
    for cfg in factors.values():
        assert "rows" not in cfg and "exit_max" not in cfg
        assert set(cfg["days"]) == set(cfg["weights"])
        assert all(60 <= n <= 504 for n in cfg["days"].values())
    assert factors["ic20"]["days"]["vol20"] == 484
