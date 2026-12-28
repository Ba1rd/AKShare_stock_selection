from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from research.broker import Bar
from research.results import Panel, ranking, choose, selection, evaluate, period, lock_key, paired, audit
from research.scoring import MODELS


def demo():
    days = [
        "2023-12-29",
        "2024-01-02",
        "2024-01-03",
        "2025-12-31",
        "2026-01-05",
        "2026-01-06",
        "2026-01-07",
    ]
    names = ["000005", "000001", "000002", "000003", "000004"]
    table = pd.DataFrame(
        [
            dict(
                date=d,
                symbol=s,
                tradestatus=1,
                isST=0,
                volume=1000000,
                **{m: (0.6 if s in names[:2] else 0.4 if s == names[2] else 0.3) for m in MODELS}
            )
            for d in days
            for s in names
        ]
    )
    tape = {(d, s): Bar(10, 10, 10) for d in days for s in names}
    return Panel(days, table, tape, dict.fromkeys(days, "偏牛"), dict.fromkeys(days, 100.0))


def test_common_rankable_universe_ties_and_no_substitution():
    a = demo()
    x = a.table
    x.loc[x.symbol == "000005", "full@35"] = np.nan
    x.loc[x.symbol == "000003", "tradestatus"] = 0
    a.tape[a.days[1], "000001"] = Bar(11, 10, 10)
    picks = ranking(x, a.days)
    assert list(picks) == list(MODELS)
    assert picks["legacy"][a.days[0]] == ("000001", "000002", "000004")
    x.loc[x.symbol == "000002", "isST"] = 1
    with pytest.raises(ValueError, match="三只"):
        ranking(x, a.days)
    with pytest.raises(ValueError, match="重复"):
        ranking(pd.concat([x, x.head(1)]), a.days)


def test_risk_adjusted_selection_prefers_base_on_ties_and_is_blind_to_2026():
    assert (
        choose(
            dict(
                base=dict(net_return=0.01, max_drawdown=0.1),
                moderate=dict(net_return=0.03, max_drawdown=0.12),
            )
        )
        == "base"
    )
    assert (
        choose(
            dict(
                base=dict(net_return=0.01, max_drawdown=0.1), cautious=dict(net_return=0, max_drawdown=0.05)
            )
        )
        == "cautious"
    )
    a = demo()
    cfg = selection(a)
    assert set(cfg["choices"].values()) == {"base"}
    assert cfg["last"] == "2025-12-31" and cfg["days"] == 3
    a.tape[a.days[-1], "000001"] = Bar(10, 11, 10)
    a.table.loc[a.table.date >= "2026", "legacy"] = 0.1
    assert cfg == selection(a)
    assert period(a, "validation").days[0] == "2025-12-31"
    b = deepcopy(cfg)
    b["choices"]["legacy"] = "moderate"
    with pytest.raises(ValueError, match="锁定"):
        evaluate(a, b)
    a.tape[a.days[1], "000001"] = Bar(10, 11, 10)
    assert lock_key(period(a, "selection")) != cfg["key"]
    with pytest.raises(ValueError, match="锁定"):
        evaluate(a, cfg)


def test_full_run_auditable_cash_no_costs_and_stress_and_terminal_mark():
    a = demo()
    r = evaluate(a, selection(a))
    v = r["validation"]["legacy"]["base"]
    assert len(v.daily) == 3 and v.stats["open_count"] == 3 and v.stats["trades"] == 6
    assert v.stats["net_return"] < 0
    assert r["validation"]["legacy"]["zero"].stats["net_return"] == 0
    assert r["validation"]["legacy"]["stress"].stats["net_return"] < v.stats["net_return"]
    assert len(r["continuous"]["full@35"]["base"].daily) == 6
    audit(v)
    v.daily[0]["cash"] += 100
    with pytest.raises(ValueError):
        audit(v)


def test_paired_block_intervals_preserve_day_pairing():
    x = np.linspace(-0.01, 0.01, 80)
    zero = paired(x, x)
    assert zero["mean_bp"] == 0 and zero["interval_bp"] == [0, 0]
    assert paired(x + 0.001, x)["mean_bp"] == pytest.approx(10)
    assert paired(x[:3], x[:3])["interval_bp"] is None
    with pytest.raises(ValueError):
        paired(x, x[1:])


def test_strict_alignment_rejects_a_dropped_score_or_unpriced_trade():
    from research.run import stock_rows

    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    raw = pd.DataFrame(
        dict(date=dates, open=10, high=11, low=9, close=10, preclose=10, volume=100, tradestatus=1, isST=0)
    )
    scores = pd.DataFrame({"date": dates, **{m: 0.5 for m in MODELS}})
    with pytest.raises(ValueError):
        stock_rows("000001", raw.iloc[:1], scores, dates)
    with pytest.raises(ValueError):
        stock_rows("000001", raw, scores.iloc[:1], dates)
    raw.loc[1, ["tradestatus", "volume"]] = 0
    table, tape = stock_rows("000001", raw, scores.iloc[:1], dates)
    assert len(table) == len(tape) == 2
    assert tape["2024-01-03", "000001"].tradestatus == 0
    with pytest.raises(ValueError):
        stock_rows("000001", raw.assign(open=11.5, high=11.5), scores, dates)


def test_exports_last_signal_unfilled_and_no_t_plus_one_exit_on_last_entry(tmp_path):
    from research.run import export

    panel = demo()
    lock = selection(panel)
    runs = evaluate(panel, lock)
    (tmp_path / "selection.json").write_text("{}", encoding="utf8")
    (tmp_path / "environment.csv").write_text("same", encoding="utf8")
    summary = export(tmp_path, panel, runs, lock)
    assert summary["stages"]["continuous"]["benchmark"]["net_return"] == 0
    assert summary["stages"]["validation"]["models"]["legacy"]["base"]["open_count"] == 3
    names = pd.read_csv(tmp_path / "top3.csv", dtype={"code": str})
    assert len(names) == len(panel.days) * 9
    assert names.loc[names.signal == panel.days[-1], "planned_buy"].isna().all()
    assert names.loc[names.signal == panel.days[-2], "planned_sell"].isna().all()
    assert names.iloc[0].code == "000001"
    ledger = pd.read_csv(tmp_path / "validation" / "legacy" / "base" / "daily.csv")
    assert ledger.date.iloc[-1] == panel.days[-1]
    assert ledger.holdings.iloc[-1] == 3


def test_leg_returns_compound_and_overnight_gap_is_excluded_from_trade():
    from research.results import legs

    p = demo()
    p.tape[p.days[1], "000001"] = Bar(10.5, 10.8, 10)
    p.tape[p.days[2], "000001"] = Bar(11, 11.6, 10.8)
    v = evaluate(p, selection(p))["selection"]["legacy"]["base"]
    trade = [t for t in v.trades if t["symbol"] == "000001"][0]
    info = legs([trade], p.tape)
    assert info["missed_gap"] == pytest.approx(0.05)
    assert info["intraday"] == pytest.approx(10.8 / 10.5 - 1)
    assert info["rest"] == pytest.approx(11.6 / 10.8 - 1)
    assert info["gross"] == pytest.approx(11.6 / 10.5 - 1)
    assert info["net"] < info["gross"] and info["n"] == 1
    assert legs([], p.tape)["net"] is None


def test_backtest_manifest_rejects_other_ranks_and_missing_events(tmp_path):
    from research.run import export
    from research.publication import verify_accounts

    panel = demo()
    lock = selection(panel)
    (tmp_path / "selection.json").write_text("{}", encoding="utf8")
    (tmp_path / "environment.csv").write_text("same", encoding="utf8")
    export(tmp_path, panel, evaluate(panel, lock), lock)
    files = verify_accounts(tmp_path)
    assert len(files) == 45 * 3 + 4
    rank = tmp_path / "top3.csv"
    orig = rank.read_bytes()
    rank.write_bytes(orig.replace(b"000001", b"999991"))
    with pytest.raises(ValueError, match="top3.csv"):
        verify_accounts(tmp_path)
    rank.write_bytes(orig)
    (tmp_path / "validation" / "legacy" / "base" / "events.csv").unlink()
    with pytest.raises(ValueError, match="events.csv"):
        verify_accounts(tmp_path)
