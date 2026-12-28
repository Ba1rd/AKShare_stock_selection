import numpy as np
import pandas as pd
import pytest

from research.regime import (macro, rotation, continuation, forward_stats, risk, style_summary)
from research.breadth import parse_month, daily_market


def fixture():
    d = pd.bdate_range('2023-01-01',periods=180)
    price=pd.Series(np.arange(180)*.25+200,index=d)
    width=pd.Series(.65,index=d)
    tech=pd.DataFrame({str(i):price**2 for i in range(3)})
    b=pd.DataFrame(dict(limit_up=78,lianban=14,max_board=5,broken_rate=.2,amount=12000,
                        high=[{'A':3}]*len(d)),index=d)
    return price,width,tech,b


def test_market_needs_three_agreeing_votes_and_valid_warmup():
    p,w,_,_=fixture()
    assert macro(p,w).iloc[118].state=="未知"
    assert macro(p,w).iloc[-1].state=="偏牛"
    assert macro(-p+500,1-w).iloc[-1].state=="偏熊"
    assert macro(p*0+10,w).iloc[-1].state=="震荡"
    w.iloc[-1]=np.nan
    assert macro(p,w).iloc[-1].state=='未知'
    assert risk('未知','cautious')==.5 and risk('偏熊','base')==1
    assert risk('偏熊','moderate')==.25
    with pytest.raises(ValueError):
        risk('偏熊','unknown')


def test_rotation_and_low_turnover_separate_participation_from_height():
    p,w,t,b=fixture()
    b.loc[b.index[-1],['amount','limit_up','lianban','broken_rate']]=[8000,22,7,.45]
    f=rotation(p,w,t,b)
    assert f.iloc[-1].liquidity=='缩量' and f.iloc[-1].amount_ratio==pytest.approx(2/3)
    assert f.iloc[-1].tech_count==3
    assert f.iloc[-1].board=='高标集中'
    assert f.iloc[-2].board=='接力活跃'
    assert f.iloc[-1].style=='趋势占优'
    pd.testing.assert_frame_equal(f.iloc[:-1],rotation(p.iloc[:-1],w.iloc[:-1],t.iloc[:-1],b.iloc[:-1]))


def test_board_continuation_requires_matching_names_next_day_and_complete_ladder():
    a=pd.Series([{'甲':3,'乙':4},{'甲':4,'丙':5},{},None,{'甲':4}])
    count,hits=continuation(a)
    assert count[:2].tolist()==[2,2] and hits[:2].tolist()==[1,0]
    assert count.iloc[2:].isna().all() and hits.iloc[2:].isna().all()


def test_future_stats_do_not_influence_rotation_and_censor_unseen_outcomes():
    p,w,t,b=fixture()
    frame=rotation(p,w,t,b)
    assert not any('future' in k for k in frame.columns)
    out=forward_stats(frame,p,t,b.high)
    assert out.tech_next20.iloc[-20:].isna().all()
    assert out.tech_next20.iloc[-21] == pytest.approx((t.iloc[-1]/t.iloc[-21]-1).mean())
    assert np.isnan(out.high_n.iloc[-1])
    result=style_summary(out)
    assert result['days']==180 and result['high_n']==179


def test_public_archive_parser_validates_date_and_fallback_and_no_future_story():
    raw="""<table><tr><th>交易日</th><th>涨停</th><th>连板</th><th>最高板</th><th>封板率</th></tr>
    <tbody><tr><td>2026-06-01</td><td>90</td><td>18</td><td>6板</td><td>80%</td></tr></tbody></table>"""
    rows=parse_month(raw,'2026-06')
    assert rows['2026-06-01']==pytest.approx((90,18,6,.2))
    with pytest.raises(ValueError):
        parse_month(raw,'2026-05')
    line=['2026-06-01',2000,3000,90,10,10,18,6,[['甲',6]],'future']
    record=daily_market(line, rows, 18000)
    assert record['lianban']==18 and record['high']=={'甲':6}
    assert record['broken_rate']==pytest.approx(.2)
    assert 'future' not in str(record)
    assert daily_market(line,{},18000)['broken_rate']==pytest.approx(.1)


def test_compares_higher_streaks_separately_and_uses_paired_day_blocks():
    from research.regime import block_delta
    p,w,t,b=fixture()
    b['high']=[{'甲':4+i%4,'乙':3} for i in range(len(p))]
    f=forward_stats(rotation(p,w,t,b),p,t,b.high)
    assert f.high5_n.iloc[:4].tolist()==[0,1,1,1]
    assert f.high5_hit.iloc[:4].tolist()==[0,1,1,0]
    f['persistent']=['缩量','正常']*90
    f['high_hit']=[1,0]*90
    f['high_n']=2
    res=block_delta(f,'persistent','缩量','正常')
    assert res['continuation']==pytest.approx([.5,.5,.5])
    assert block_delta(f,'persistent','缩量','放量')['continuation'] is None
    assert style_summary(f)['high5_n']==int(f.high5_n.sum())


def test_broken_or_internally_conflicting_lists_never_count_as_failures():
    for v in [[['A',3],['A',4]], [['A',3]], [['B',2],['A',4]]]:
        row=daily_market(['2026-12-01',10,10,16,0,2,5,4,v],{},3000)
        assert row['high'] is None


def test_ladder_conflict_sensitivity_preserves_source_and_excludes_both_neighbors():
    import research.regime as regime

    def record(height, count, archive_height):
        day = '2026-06-01'
        line = [day, 10, 10, 16, 0, 2, count, height, [['甲', height], ['乙', 3], ['乙', 3]]]
        return daily_market(line, {day: (16, 6, archive_height, .2)}, 3000)

    daily = pd.DataFrame([record(3, 2, 3), record(4, 2, 5), record(5, 1, 5),
                          record(6, None, 6), record(7, 3, 7)])
    assert daily['top_mismatch'].tolist() == [False, True, False, False, False]
    assert daily['count_mismatch'].tolist() == [False, False, True, False, False]
    assert daily.lianban.tolist() == [6] * 5
    assert daily.max_board.tolist() == [3, 5, 5, 6, 7]
    lists = regime.strict_ladders(daily)
    assert lists.count() == 3
    main_n, main_ok = continuation(daily.high)
    strict_n, strict_ok = continuation(lists)
    assert main_n.sum() == 8 and main_ok.sum() == 4
    assert strict_n.iloc[:3].isna().all() and strict_n.iloc[-1:].isna().all()
    assert strict_n.iloc[3] == 2 and strict_ok.iloc[3] == 1
