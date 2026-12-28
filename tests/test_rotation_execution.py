import numpy as np
import pandas as pd
import pytest

from research.broker import Bar, Fees, ZERO, limits, simulate as v5, charges, size_order
from research.rotation.execution import Tape, DayPlan, simulate, labels, allowances, charge_fen, caps

S = ("000001", "300001", "688001")


def fixture(n=6, start="2024-01-02", names=S):
    dates = tuple(pd.bdate_range(start, periods=n).strftime("%Y-%m-%d"))
    shape = (n, len(names))
    prices = np.full(shape, 1000, dtype="i4")
    flags = np.zeros(shape, dtype=bool)
    return Tape(
        dates, names, prices.copy(), prices.copy(), prices.copy(), ~flags, flags.copy(), flags.copy()
    )


@pytest.mark.parametrize("h", [2, 3, 20, 60])
def test_deferred_and_matured(h):
    t = fixture(h + 4)
    t.close[h, 0] = 900
    t.pre[h + 1, 0] = 900
    t.trading[h + 1, 0] = False
    t.close[h + 1, 0] = 900
    t.pre[h + 2, 0] = 900
    t.close[h + 2, 0] = 940
    ret, exits = labels(t, h)
    r = simulate(t, {0: DayPlan(S, h)})
    assert exits[0].tolist() == [h + 2, h, h]
    assert r.stats["sell_deferred"] == 2
    assert r.daily[0]["holdings"] == 3
    assert r.stats["trades"] == 3
    for row in r.trades:
        j = S.index(row["symbol"])
        assert row["return"] == pytest.approx(ret[0, j], abs=1e-10)
        assert row["sell"] == t.dates[exits[0, j]]
        assert row["buy"] == t.dates[1]
        assert row["held"] >= h
    assert np.isnan(ret[-h:]).all()
    assert (exits[-h:] == -1).all()
    assert r.stats["trade_win"] == 0
    assert r.stats["final"] == pytest.approx(1e6 + sum(x["pnl"] for x in r.trades))


def test_death_censor_and_adjustments():
    t = fixture()
    t.dead[2:, 0] = True
    t.trading[2:, 0] = False
    t.close[2:, 0] = 0
    t.pre[2:, 0] = 0
    t.trading[3:, 1] = False
    t.pre[1, 2] = t.open[1, 2] = t.close[1, 2] = 800
    t.pre[2:, 2] = 400
    t.close[2:, 2] = t.open[2:, 2] = 400
    y, exits = labels(t, 3, ZERO)
    r = simulate(t, {0: DayPlan(S, 3)}, costs=ZERO)
    assert exits[0].tolist() == [2, -1, 3]
    assert y[0, 0] == -1 and np.isnan(y[0, 1]) and y[0, 2] == 0
    assert r.stats["open_count"] == r.stats["writeoffs"] == 1
    assert r.stats["sell_deferred"] == 3
    assert r.stats["trades"] == 2 and r.stats["adjustments"] == 1
    assert r.trades[0]["return"] == -1
    assert r.trades[1]["adjustment"] == 2 and r.trades[1]["return"] == 0


def test_buy_rejection_no_substitute_and_no_entry():
    t = fixture(names=(*S, "600001"))
    t.open[1, 0] = 1100
    t.st[1, 1] = True
    t.trading[1, 2] = False
    r = simulate(t, {0: DayPlan(S, 2), 1: DayPlan(S, 2, 0)})
    assert [x["reason"] for x in r.events] == ["limit_up", "risk_warning", "suspended"]
    assert r.stats["final"] == 1e6
    assert r.stats["trade_win"] is None and r.stats["day_win"] == 0
    y, _ = labels(t, 2)
    assert np.isnan(y[0, :3]).all() and y[0, 3] < 0
    with pytest.raises(ValueError):
        DayPlan(S, 1)
    with pytest.raises(ValueError):
        labels(t, 1)
    with pytest.raises(ValueError):
        DayPlan((S[0],) * 3, 2)


def test_caps_and_cash_lock():
    t = fixture()
    # A previous batch still occupies cash and counts toward the name cap at the next open.
    plan = DayPlan(S, 2, 1, (100, 400000, 400000))
    r = simulate(t, {0: plan, 1: plan, 2: DayPlan(S, 60)})
    assert r.events[0]["reason"] == "lot_size"
    for e in r.events:
        if e["side"] == "buy" and e["date"] == t.dates[2] and e["symbol"] == S[1]:
            assert e["budget"] == pytest.approx(r.daily[0]["nav"] * 0.15 - r.events[1]["value"], abs=0.011)
    assert min(d["cash"] for d in r.daily) >= 0
    assert r.stats["open_count"] == 3
    assert r.stats["turnover"] > 0


def test_h2_v5_ledger_equivalence():
    t = fixture(20)
    t.close[2, 0] = 931
    t.pre[3, 0] = 950
    t.open[4, 2] = 1200
    t.trading[3, 1] = False
    t.close[6, 1] = 800
    tape = {
        (d, s): Bar(t.open[i, j] / 100, t.close[i, j] / 100, t.pre[i, j] / 100, 1, int(t.trading[i, j]))
        for i, d in enumerate(t.dates)
        for j, s in enumerate(S)
    }
    ref = v5(t.dates, {d: S for d in t.dates}, tape)
    new = simulate(t, {i: DayPlan(S, 2) for i in range(len(t.dates))})
    for a, b in zip(ref.daily, new.daily, strict=True):
        for field in ("nav", "cash", "marked", "holdings", "drawdown"):
            assert a[field] == pytest.approx(b[field], abs=1e-8)
    for k in ref.stats:
        assert ref.stats[k] == pytest.approx(new.stats[k], abs=1e-8)


def test_cent_rounding_and_band_equivalence():
    rng = np.random.default_rng(42)
    prices = rng.integers(1, 100000, (8, 3))
    t = fixture(8)
    t.pre[:] = prices
    t.st[2] = True
    low, high = caps(t)
    for i, d in enumerate(t.dates):
        for j, s in enumerate(S):
            expected = limits(s, prices[i, j] / 100, d, t.st[i, j])
            assert (low[i, j], high[i, j]) == tuple(round(p * 100) for p in expected)
    for cost in [Fees(), ZERO, Fees(slippage=0.0015)]:
        for cash in [555555, 16666666, 151]:  # fen
            count = allowances(t.symbols, cash, high, cost)
            for i in range(len(prices)):
                for j, s in enumerate(S):
                    assert count[i, j] == size_order(s, cash / 100, high[i, j] / 100, cost)
        for sell in (False, True):
            got = charge_fen(prices, sell, cost, False)
            for index in np.ndindex(prices.shape):
                ref = charges(prices[index] / 100, sell, cost)
                assert {k: round(v * 100) for k, v in ref.items()} == {k: v[index] for k, v in got.items()}


def test_early_stamp_and_minimum():
    f = charge_fen(120000, True, Fees(), True)
    assert f["commission"] == 500 and f["stamp"] == 120
    assert charge_fen(120000, True, Fees(), False)["stamp"] == 60
    assert sum(charge_fen(120000, True, ZERO, True).values()) == 0


def test_retiring_after_st_lift_is_excluded_on_effective_day_only():
    from research.rotation.features import indicators

    symbols = ("600190", "300391", "000001")
    t = fixture(72, "2025-03-26", symbols)
    i = t.dates.index("2025-06-30")
    assert not t.st[i, 0]
    assert t.conditions[0][i - 1, 0] == 0
    assert t.conditions[0][i, 0] != 0
    assert t.conditions[0][i, 1] == 0
    assert t.conditions[1][i, 0] == 0
    assert np.isnan(labels(t, 2)[0][i - 1, 0])
    ctx = pd.DataFrame({"mkt_ret20": 0.0}, index=pd.to_datetime(t.dates))
    x = indicators(t, t.open, t.close, np.full_like(t.open, 2000), ctx)
    assert x["eligible"][i - 1, 0] and not x["eligible"][i, 0]
    assert x["eligible"][i, 1:].all()


def test_retirement_opening_day_has_no_price_band_for_existing_holdings():
    symbols = ("600190", "300391", "000001")
    t = fixture(5, "2025-06-26", symbols)
    assert t.dates[2] == "2025-06-30"
    t.close[2:4, 0] = 450
    t.pre[3, 0] = 500
    assert t.conditions[1][2, 0] == 0
    assert t.conditions[1][3, 0] == 5
    y, exit_day = labels(t, 2)
    assert y[0, 0] < -0.55 and exit_day[0, 0] == 2
    trade = simulate(t, {0: DayPlan(symbols, 2)}).trades[0]
    assert trade["sell"] == t.dates[2] and trade["return"] == pytest.approx(y[0, 0])
