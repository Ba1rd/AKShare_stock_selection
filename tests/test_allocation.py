import numpy as np
import pytest

from research.broker import ZERO
from research.rotation.evidence import audit
from research.rotation.execution import Tape, simulate


def toy():
    prices = np.full((6, 7), 1000)
    active = np.ones_like(prices, dtype=bool)
    return Tape(tuple(f"2024-02-{i:02}" for i in range(1, 7)),
                tuple(f"{i:06}" for i in range(7)), prices.copy(), prices.copy(),
                prices.copy(), active, ~active, ~active)


def test_pooled_orders_do_not_spend_sell_cash_or_sell_locked_positions():
    from research.rotation.execution import Ticket
    tape = toy()
    tape.trading[2, 0] = False
    def plan(lots, i, nav, cash):
        if i == 0:
            return {}, [Ticket(0, 1, cash, 20, "core")]
        assert lots[0].sleeve == "core"
        return {(0, 0): "weak"}, []
    run = simulate(tape, {}, last=3, costs=ZERO, capital=11000, allocator=plan)
    audit(run)
    assert [e["reason"] for e in run.events] == ["filled", "suspended", "filled"]
    assert run.trades[0]["exit_rule"] == "weak"
    assert run.trades[0]["sell"] == tape.dates[3]
    assert [r["core"] for r in run.daily] == pytest.approx([10/11, 10/11, 0])


def test_orders_reject_double_allocation_of_one_symbol():
    from research.rotation.execution import Ticket
    def plan(*args):
        return {}, [Ticket(0, 1, 1000000, 20, role) for role in ("core", "trend")]
    with pytest.raises(ValueError, match="重复"):
        simulate(toy(), {}, allocator=plan)


def test_exits_wait_for_deterioration_and_recycle_only_available_cash():
    from research.rotation.allocation import Decision, Policy, allocate
    from research.rotation.execution import Position
    tape = toy()
    lot = Position(0, 0, 20, 200, 200000, sleeve="core")
    def choose(relative, rank):
        day = Decision({"core": .75}, {"core": (0, 1, 2)}, {"core": 20},
                       np.full(7, 1e7), np.full(7, relative), np.full(7, rank), np.zeros(7))
        return allocate(Policy("x", 1, exit="weak"), day, tape, [lot], 5, 10000000, 9800000)
    assert not choose(-.08, 1)[0]
    assert not choose(.02, 300)[0]
    exits, tickets = choose(-.08, 300)
    assert exits == {(0, 0): "weak"}
    assert {order.j for order in tickets} == {1, 2}
    assert sum(order.budget for order in tickets) <= 2400000


def test_review_renews_leaders_and_exits_laggards():
    from research.rotation.allocation import Decision, Policy, trigger
    from research.rotation.execution import Position
    lot = Position(1, 0, 60, 100, 100000, sleeve="core")
    day = Decision({}, {}, {}, None, [0], [80], [20])
    policy = Policy("renew", 1, exit="review", horizon=60)
    assert trigger(policy, day, lot, 20) is None
    assert trigger(policy, day, lot, 21) == "review"
    day.rank[0] = 4
    assert trigger(policy, day, lot, 21) is None


def test_round_one_contains_short_and_renewable_horizons():
    from research.rotation.allocation_run import strategies
    assert strategies(1)["review"].horizon > strategies(1)["weak"].horizon
    assert all(p.round == 1 for p in strategies(1).values())


def test_reallocate_to_next_ranked_stock_when_first_choice_has_hit_cap():
    from research.rotation.allocation import Decision, Policy, allocate
    from research.rotation.execution import Position
    tape = toy()
    day = Decision({"core": .75}, {"core": (0, 1, 2, 3)}, {"core": 20},
                   np.full(7, 1e7), np.zeros(7), np.ones(7), np.zeros(7))
    lots = [Position(0, 0, 20, 1000, 1000000, sleeve="core")]
    _, orders = allocate(Policy("x", 2, cap=.10, refill=True), day, tape, lots, 1, 10000000, 9000000)
    assert [(o.j, o.budget) for o in orders] == [(j, 800000) for j in (1, 2, 3)]


def test_style_transfers_risk_between_distinct_books_and_closes_short_on_defense():
    from research.rotation.allocation import targets, Policy
    def weights(style, pressure=False):
        state = dict(bull=75, pressure=pressure, style=style)
        return targets(Policy("x", 3, style="balanced"), state)
    hot, trend, stress = weights("短线"), weights("趋势"), weights("防守", True)
    assert hot["short"] > trend["short"] and hot["trend"] < trend["trend"]
    assert stress["short"] == 0 and sum(stress.values()) < sum(hot.values()) <= 1


def test_budgets_share_same_name_limits_and_cannot_front_run_closing_sales():
    from research.rotation.allocation import Decision, Policy, allocate
    from research.rotation.execution import Position
    tape = toy()
    d = Decision({"core": .5, "trend": .25}, {"core": (0, 1, 2), "trend": (0, 3, 4)},
                 {"core": 20, "trend": 20}, np.full(7, 1e7), np.zeros(7), np.ones(7), np.zeros(7))
    p = Policy("x", 3, cap=.06)
    _, orders = allocate(p, d, tape, [], 0, 10000000, 10000000)
    assert len([o for o in orders if o.j == 0]) == 1
    assert max(o.budget for o in orders) <= 600000
    assert [o.rank for o in orders if o.sleeve == "trend"] == [2, 3]
    lots = [Position(0, 0, 2, 8000, 8000000, sleeve="core")]
    assert not allocate(p, d, tape, lots, 1, 10000000, 2000000)[1]


def test_consolidated_cash_excludes_pending_etf_dividends_and_nav_includes_them():
    from research.rotation.fund import FundBar, hold
    from research.rotation.allocation import consolidate
    tape = toy()
    idle = simulate(tape, {}, last=3, capital=6000)
    dates = tape.dates[:4]
    bars = {d: FundBar(3000, 3000, 0, "", 3300) for d in dates}
    bars[dates[2]] = FundBar(2900, 2900, 100, dates[3], 3190)
    bars[dates[3]] = FundBar(2900, 2900, 0, "", 3190)
    fund = hold(bars, dates, 3300, ZERO)
    combined = consolidate(idle, fund)
    assert [r["nav"] for r in combined.daily] == [9300]*3
    assert [r["cash"] for r in combined.daily] == [6300, 6300, 6400]
    assert combined.daily[1]["etf"] == pytest.approx(2900/9300)
    assert combined.daily[1]["receivable"] == 100
    assert combined.stats["max_drawdown"] == 0
    idle.daily[0]["date"] = "bad"
    with pytest.raises(ValueError):
        consolidate(idle, fund)


def test_cushion_schedules_keep_the_core_and_fund_the_short_book_only_on_relay():
    from research.rotation.allocation import Policy, targets
    from research.rotation.allocation_run import source
    p = Policy("x", 5, style="anchor", pullback=True)
    regular = targets(p, dict(style="趋势", pressure=False, bull=73))
    relay = targets(p, dict(style="短线", pressure=False, bull=73))
    assert regular["core"] == relay["core"] and regular["trend"] > relay["trend"]
    assert relay["short"] > regular["short"] == 0
    assert source("short", p) == "sector_dip"
    assert source("trend", p) == "sector_trend"


def test_pass_requires_both_return_and_drawdown_and_shift_comparison():
    from research.rotation.allocation_run import beat, strategies
    fixed = dict(net_return=.3, max_drawdown=.10)
    assert beat(dict(net_return=.31, max_drawdown=.10), fixed)
    assert not beat(dict(net_return=.3, max_drawdown=.09), fixed)
    assert not beat(dict(net_return=.4, max_drawdown=.11), fixed)
    assert len(strategies(6)) > len(strategies(5))


def test_switch_off_a_sleeve_without_reassigning_its_cash():
    from research.rotation.allocation import Policy, targets
    p = Policy("x", 6, style="anchor", exposure=.70, omit="short")
    assert targets(p, dict(style="短线", bull=70, pressure=False)) == {"core": .70, "trend": .04, "short": 0}


def test_constant_budget_control_and_the_reporting_trade_counts():
    from research.rotation.allocation_run import strategies, exit_totals
    from research.rotation.allocation import targets
    policy = strategies(7)["constant"]
    assert targets(policy, dict(style="短线", bull=70, pressure=False)) == targets(
        policy, dict(style="趋势", bull=70, pressure=False))
    rows = [dict(exit_rule="weak", credit=100., held=7, h=20),
            dict(exit_rule="weak", credit=300., held=21, h=20),
            dict(exit_rule="expiry", credit=200., held=20, h=20)]
    result = exit_totals(rows)
    assert len(result) == 1 and result[0]["value"] == 100. and result[0]["count"] == 1


def test_pooled_daily_record_reflects_signal_targets():
    from research.rotation.allocation import Decision, Policy, stocks
    d = Decision({"core": .7, "trend": .10}, {"core": (0, 1, 2), "trend": (0, 3, 4)},
                 {"core": 20, "trend": 20}, np.full(7, 1e7), np.zeros(7), np.ones(7), np.zeros(7))
    run = stocks(toy(), {0: d}, (0, 1), Policy("x", 1), 100000, ZERO)
    assert run.daily[0]["multiplier"] == pytest.approx(.8)


def test_unfilled_weak_sale_may_be_cancelled_but_expiry_keeps_retrying():
    from research.rotation.execution import Ticket
    tape = toy()
    tape.trading[2, 0] = tape.trading[4, 0] = False
    def plan(lots, i, nav, cash):
        if i == 0:
            return {}, [Ticket(0, 1, cash, 4, "core")]
        return ({(0, 0): "weak"} if i == 1 else {}), []
    run = simulate(tape, {}, costs=ZERO, capital=11000, allocator=plan)
    assert [(r["date"], r["exit_rule"]) for r in run.events[1:]] == [
        (tape.dates[2], "weak"), (tape.dates[4], "expiry"), (tape.dates[5], "expiry")]
    audit(run)
