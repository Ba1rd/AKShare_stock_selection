import pytest

from research.broker import Fees, ZERO


DATES = ("2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
CSV = """date,open,close,volume,dividend,pay_date
2023-12-29,4.000,4.005,10000,0,
2024-01-02,3.805,4.100,10000,0,
2024-01-03,4.000,4.000,10000,0.100,2024-01-05
2024-01-04,4.000,4.000,10000,0,
2024-01-05,4.000,3.900,10000,0,
"""


def tape(tmp_path, data=CSV, dates=DATES):
    from research.rotation.fund import read_fund
    path = tmp_path / "fund.csv"
    path.write_text(data, encoding="utf8")
    return read_fund(path, dates)


def test_buy_once_at_open_with_lots_reserved_at_mill_precision_and_costs(tmp_path):
    from research.rotation.fund import hold
    # 4.005 * 1.10 rounds up to 4.406. Reserving 1,000 shares costs 4,413.20.
    run = hold(tape(tmp_path), DATES, 4412.90, Fees())
    buy = run.events[0]
    assert (buy["signal"], buy["date"], buy["symbol"]) == (*DATES[:2], "510300")
    assert (buy["shares"], buy["price"], buy["value"]) == (900, 3.805, 3424.50)
    assert (buy["commission"], buy["slippage"], buy["cash_flow"]) == (5, 1.71, -3431.21)
    assert run.stats["stamp"] == run.stats["transfer"] == 0
    assert run.stats["open_count"] == 1 and not run.trades
    first = run.daily[0]
    assert (first["cash"], first["marked"], first["nav"]) == (981.69, 3690, 4671.69)
    assert first["daily_return"] == pytest.approx(4671.69 / 4412.90 - 1)
    for opening in ("3.805", "4.400"):
        bars = tape(tmp_path, CSV.replace("3.805", opening))
        assert hold(bars, DATES, 4413.20, Fees()).events[0]["shares"] == 1000


def test_dividend_is_receivable_until_paid_once_and_never_reinvested(tmp_path):
    from research.rotation.fund import hold
    bars = tape(tmp_path)
    run = hold(bars, DATES, 4412.90, Fees())
    assert [(e["side"], e["date"], e["cash_flow"]) for e in run.events] == [
        ("buy", DATES[1], -3431.21), ("ex_dividend", DATES[2], 0), ("dividend", DATES[4], 90)]
    assert all(e["sleeve"] == "etf" and e["shares"] == 900 for e in run.events)
    assert [d["date"] for d in run.daily] == list(DATES[1:])
    assert [d["adjustments"] for d in run.daily] == [0, 1, 0, 0]
    assert [d["receivable"] for d in run.daily] == [0, 90, 90, 0]
    assert [d["nav"] for d in run.daily] == [4671.69, 4671.69, 4671.69, 4581.69]
    assert run.daily[1]["exposure"] == pytest.approx(3600 / 4671.69)
    assert run.daily[-1]["drawdown"] == pytest.approx(90 / 4671.69)
    assert run.daily[-1]["cash"] == 1071.69
    assert hold(bars, DATES[:-1], 4412.90, Fees()).daily == run.daily[:-1]


def test_buyer_on_ex_date_uses_adjusted_cap_but_earns_no_dividend(tmp_path):
    from research.rotation.fund import hold
    run = hold(tape(tmp_path), DATES[1:], 4400, ZERO)
    buy, = run.events
    assert buy["shares"] == 1000
    assert all(d["cash"] == 400 and d["receivable"] == 0 for d in run.daily)
    assert run.stats["final"] == 4300


@pytest.mark.parametrize("opening,capital,reason", [
    ("4.406", 5000, "limit_up"), ("3.805", 440, "lot_size")])
def test_unfilled_order_leaves_cash_untouched(tmp_path, opening, capital, reason):
    from research.rotation.fund import hold
    run = hold(tape(tmp_path, CSV.replace("3.805", opening)), DATES, capital, ZERO)
    event, = run.events
    assert event["reason"] == reason
    assert run.stats["open_count"] == 0
    assert all(d["nav"] == d["cash"] == capital for d in run.daily)


@pytest.mark.parametrize("old,new", [
    ("2024-01-04", "2024-01-03"), ("2024-01-04,4.000,4.000,10000,0,\n", ""),
    ("3.805", "NaN"), ("4.100", "0"), ("3.805", "3.8055"), ("10000", "0"),
    ("3.805", "4.407"), ("3.900", "3.599"), ("0.100", "4.100"),
    ("0.100", "-0.100"), ("0.100,2024-01-05", "0.100,"),
    ("0.100,2024-01-05", "0.100,2024-01-02"), ("0.100,2024-01-05", "0,2024-01-05"),
    ("0.100,2024-01-05", "0.100,20240105"), ("pay_date", "payment")])
def test_read_fund_rejects_invalid_quotes_calendar_and_payouts(tmp_path, old, new):
    with pytest.raises(ValueError):
        tape(tmp_path, CSV.replace(old, new))


def test_hold_requires_contiguous_signal_and_nav_dates_and_positive_capital(tmp_path):
    from research.rotation.fund import hold
    bars = tape(tmp_path)
    for dates in (DATES[:1], DATES[::2], DATES[::-1], (DATES[0], DATES[0]), ("missing", *DATES)):
        with pytest.raises(ValueError):
            hold(bars, dates, 1000, ZERO)
    for capital in (0, float("nan")):
        with pytest.raises(ValueError):
            hold(bars, DATES, capital, ZERO)
