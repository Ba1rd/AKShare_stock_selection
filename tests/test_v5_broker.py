from dataclasses import replace
import math

import pytest

from research.broker import (Bar, Fees, ZERO, charges, limits, size_order, simulate, metrics)

D = ["2025-01-02","2025-01-03","2025-01-06","2025-01-07","2025-01-08"]
S = ("600000","300750","688981")


def tape():
    return {(d,s):Bar(10,10,10) for d in D for s in S}


def test_fees_rounding_tax_and_minimum():
    assert charges(1000,False,Fees()) == dict(commission=5,transfer=.01,stamp=0,slippage=.5)
    assert charges(100000,True,Fees()) == dict(commission=25,transfer=1,stamp=50,slippage=50)
    assert sum(charges(12000,True,ZERO).values()) == 0
    assert charges(100,True,Fees()).get('stamp')==.05
    with pytest.raises(ValueError):
        Fees(slippage=-1)


def test_main_star_chinext_and_st_by_session():
    assert limits("600000",10.05,D[1],False)==(9.05,11.06)
    assert limits("000001",10,"2026-07-03",True)==(9.5,10.5)
    assert limits("000001",10,"2026-07-06",True)==(9,11)
    for s in S[1:]:
        assert limits(s,10,D[1],True)==(8,12)
    assert limits("600000",.03,D[1],False)==(.02,.04)
    with pytest.raises(ValueError):
        limits("430047",10,D[1],False)


def test_quantity_uses_preopen_cap_and_cash_including_minimum():
    assert size_order("000001",1999,10,ZERO)==100
    assert size_order("000001",2000,10,Fees())==100
    assert size_order("688001",1999,10,ZERO)==0
    assert size_order("688001",2010,10,ZERO)==201
    assert [size_order(s,9e8,10,ZERO) for s in S]==[1000000,300000,100000]


def test_budget_picks_entry_and_exit_clock():
    market=tape()
    market[D[1],S[0]]=Bar(10,10.1,10)
    market[D[2],S[0]]=Bar(10.2,11,10.1)
    result=simulate(D[:3],{D[0]:S},market,costs=ZERO,capital=66000)
    assert len(result.trades)==3 and result.daily[0]["holdings"]==3
    a=result.trades[0]
    assert (a["signal"],a["buy"],a["sell"],a["shares"])==(D[0],D[1],D[2],1000)
    assert a["pnl"]==1000
    assert a["return"]==pytest.approx(.10)
    assert [t['shares'] for t in result.trades] == [1000, 900, 916]
    assert result.daily[0]['cash']==37840 and result.daily[1]['cash']==67000
    assert result.stats['net_return']==pytest.approx(1000/66000)
    assert result.stats['trade_win']==pytest.approx(1/3)
    assert result.stats['day_win']==1 and result.stats['open_count']==0


def test_no_lookahead_into_entry_day_and_no_same_day_sale():
    a=tape()
    b=tape()
    b[D[1],S[0]]=Bar(10.6,10.99,10)
    x,y=(simulate(D[:2],{D[0]:S},m,costs=ZERO,capital=66000) for m in (a,b))
    assert x.daily[0]['holdings']==3 and x.stats['open_count']==3
    assert not x.trades and x.stats['trade_win'] is None
    assert x.events[0]['shares']==y.events[0]['shares']==1000
    assert x.events[0]['price']==10 and y.events[0]['price']==10.6


def test_buy_blocks_are_not_backfilled_and_suspension_is_not_zero_value():
    a=tape()
    a[D[1],S[0]]=Bar(11,10,10)
    a[D[1],S[1]]=Bar(10,10,10,tradestatus=0)
    a[D[1],S[2]]=Bar(10,10,10,is_st=1)
    x=simulate(D[:3],{D[0]:S},a)
    assert [e['reason'] for e in x.events]==['limit_up','suspended','risk_warning']
    assert x.stats['buy_rejected']==3 and x.stats['max_drawdown']==0
    assert all(d['cash']==1_000_000 for d in x.daily)
    a[D[1],S[0]]=Bar(11.01,11.01,10)
    y=simulate(D[:3],{D[0]:S},a)
    assert y.events[0]['reason']=='outside_band'


def test_limit_down_then_halt_then_sell_without_forward_fills_or_borrowing():
    m=tape()
    m[D[2],S[0]]=Bar(9,9,10)
    m[D[3],S[0]]=Bar(9,9,9,volume=0)
    m[D[4],S[0]]=Bar(9,9.6,9)
    x=simulate(D,{D[0]:S},m,costs=ZERO,capital=66000)
    a=x.trades[-1]
    assert a['symbol']==S[0] and a['sell']==D[4] and a['pnl']==-400
    assert x.stats['sell_deferred']==2
    assert x.stats['max_drawdown']==pytest.approx(1000/66000)
    assert x.daily[2]['nav']==65000 and x.daily[1]['nav']==65000
    assert x.stats['open_count']==0


def test_same_name_repeated_is_separate_lot_and_terminal_position_is_marked():
    m=tape()
    x=simulate(D[:3],{D[0]:S,D[1]:S},m)
    assert len(x.trades)==3 and x.stats['open_count']==3
    assert min(i['cash'] for i in x.daily)>=0
    assert x.stats['net_return']<0 and x.stats['trade_win']==0
    assert x.stats['fees']>0 and x.stats['slippage']>0
    assert x.stats['max_drawdown']==pytest.approx(-x.stats['net_return'])
    assert abs(1_000_000 - x.daily[-1]['nav'] - x.stats['fees'] - x.stats['slippage'])<1e-6


def test_preclose_adjustment_is_overnight_only_and_available_cash_is_not_inflated():
    m=tape()
    m[D[2],S[0]]=Bar(9,9,9)
    x=simulate(D[:3],{D[0]:S},m,costs=ZERO)
    assert x.trades[0]['return']==pytest.approx(0)
    assert x.stats['net_return']==pytest.approx(0) and x.stats['adjustments']==1


def test_controls_flow_from_signal_day_and_price_tape_missing_fails():
    x=simulate(D[:3],{D[0]:S},tape(),multipliers={D[0]:0,D[1]:1})
    assert not x.trades and x.stats['net_return']==0
    with pytest.raises(ValueError):
        simulate(D,{D[0]:S},{})
    with pytest.raises(ValueError):
        simulate(D,{D[0]:[S[0]]*3},tape())
    with pytest.raises(ValueError):
        simulate(D[::-1],{},tape())
    with pytest.raises(ValueError):
        simulate(D,{D[0]:S},tape(),multipliers={D[0]:1.2})


def test_drawdown_from_start_and_initial_fees_with_no_trades():
    d=[dict(nav=95,exposure=0,cash=95),dict(nav=110,exposure=0,cash=110),
       dict(nav=88,exposure=0,cash=88)]
    stats=metrics(d,[],[],100,0)
    assert stats['max_drawdown']==pytest.approx(.2)
    assert stats['day_win']==pytest.approx(1/3)
    assert math.isfinite(stats['net_return'])
