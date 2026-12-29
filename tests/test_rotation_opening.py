import numpy as np
import pytest

from research.rotation.execution import DayPlan, Tape

NAMES = ("000001", "300114", "600001")
DAY = "2026-12-29"


def tape():
    prices = np.full((3, 3), 1000, dtype="i4")
    flags = np.zeros_like(prices, dtype=bool)
    return Tape(("2026-12-24", "2026-12-25", "2026-12-28"), NAMES, prices.copy(), prices.copy(),
                prices.copy(), ~flags, flags.copy(), flags.copy())


def quotes():
    return [dict(symbol=s, code=code, name="A", kind="stock", prev="10.00", qq_prev="10",
                 open="9.90", qq_open="9.900", last="10.10", volume="20000", status="00",
                 quote_time=DAY + " 09:30:33", qq_time=DAY + " 09:30:31")
            for s, code in zip(NAMES, ("000001", "302132", "600001"))]


@pytest.mark.parametrize("field,value", [
    ("qq_prev", "9.99"), ("qq_open", "9.89"), ("last", "0"), ("volume", "0"),
    ("quote_time", "2026-12-30 09:30:33"), ("quote_time", DAY + " 09:24:00"),
    ("qq_time", "2026-12-28 09:30:32"), ("code", "300114"),
])
def test_invalid_or_stale_quote_rejected(field, value):
    from research.rotation.opening import snapshot
    rows = quotes()
    rows[1][field] = value
    with pytest.raises(ValueError):
        snapshot(tape(), rows, set(NAMES))


def test_missing_duplicate_and_unexplained_reference_change_rejected():
    from research.rotation.opening import snapshot
    rows = quotes()
    for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], prev="9.99", qq_prev="9.99"), *rows[1:]]):
        with pytest.raises(ValueError):
            snapshot(tape(), bad, set(NAMES))


def test_buy_reserves_limit_cash_and_marks_without_selling():
    from research.rotation.opening import account, snapshot
    rows = quotes()
    rows[1].update(open="12", qq_open="12", last="12")
    rows[2]["name"] = "*ST A"
    t = tape()
    book = dict(date=t.dates[-1], cash="1000000", nav="1000000", holdings="0", marked="0")
    q = snapshot(t, rows, set(NAMES))
    a, orders, old = account("test", t, book, [], DayPlan(NAMES, 2), q)
    assert [r["reason"] for r in orders] == ["filled", "limit_up", "risk_warning"]
    assert [r["shares"] for r in orders] == [15100, 0, 0]
    assert orders[1]["code"] == "302132"
    assert old == [] and a["filled"] == 1
    # 149490 gross, 37.37 commission + 1.49 transfer + 74.75 slippage.
    assert a["buy_cost"] == 113.61 and a["new_debit"] == 149603.61
    assert a["open_nav"] == 999886.39 and a["last_nav"] == 1002906.39
    assert a["new_last_pnl"] == 2906.39


def test_zero_risk_keeps_adjusted_overdue_lot_and_checks_cash():
    from research.rotation.opening import account, snapshot
    t = tape()
    t.close[1, 0] = 2000
    events = [dict(side="buy", reason="filled", signal=t.dates[0], symbol=NAMES[0], h="2",
                   shares="100", cash_flow="-2006.02", date=t.dates[1]),
              dict(side="sell", reason="limit_down", signal=t.dates[0], symbol=NAMES[0], cash_flow="")]
    book = dict(date=t.dates[-1], cash="997993.98", nav="999993.98", holdings="1", marked="2000")
    q = snapshot(t, quotes()[:1], {NAMES[0]})
    plan = DayPlan(NAMES, 2, risk=0)
    a, orders, old = account("test", t, book, events, plan, q)
    assert orders == [] and a["due"] == 1 and old[0]["adjustment"] == 2
    assert a["old_open_pnl"] == -20 and a["old_last_pnl"] == 20
    assert a["last_nav"] == 1000013.98 and a["cash"] == 997993.98
    with pytest.raises(ValueError):
        account("test", t, dict(book, cash="998000"), events, plan, q)


def test_lock_rejects_modified_csv(tmp_path):
    from research.rotation.opening import locked_rows
    (tmp_path / "top3.csv").write_text("model,signal\ntest,2026-12-28\n")
    with pytest.raises(ValueError):
        locked_rows(tmp_path, {"top3.csv": "invalid"}, "top3.csv")


def test_require_complete_current_signal_and_sort_by_rank():
    from research.rotation.opening import plans
    rows = [dict(model="m", signal="2026-12-28", rank=str(i), symbol=s, h="2", risk="1", limit="")
            for i, s in enumerate(NAMES, 1)]
    assert plans(rows[::-1], tape(), {"m"})["m"].names == NAMES
    for invalid in (rows[:-1], [*rows, rows[0]], [dict(rows[0], signal=DAY), *rows[1:]]):
        with pytest.raises(ValueError):
            plans(invalid, tape(), {"m"})


def test_run_rejects_tampered_panel_before_writing(tmp_path, monkeypatch):
    from research.rotation import opening
    monkeypatch.setattr(opening, "read_panel", lambda out: (tape(), {}, None, {}, "tampered"))
    with pytest.raises(ValueError, match="面板"):
        opening.run(tmp_path, tmp_path / "quotes.csv", tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def test_empty_orders_and_holdings_keep_csv_columns(tmp_path):
    from research.rotation.opening import export
    dest = tmp_path / "dest"
    export(dest, [{"model": "flat"}], [], [])
    for name, fields in (("orders", {"model", "reason", "debit"}), ("holdings", {"model", "due", "shares"})):
        rows = (dest / f"{name}.csv").read_text(encoding="utf-8-sig").splitlines()
        assert len(rows) == 1 and fields <= set(rows[0].split(","))


def test_opening_does_not_overwrite_an_existing_snapshot(tmp_path):
    from research.rotation.opening import run

    path = tmp_path / "accounts.csv"
    path.write_text("original")
    with pytest.raises(FileExistsError):
        run(tmp_path, tmp_path / "quotes.csv", tmp_path)
    assert path.read_text() == "original"
