import pandas as pd
import pytest

from research.feeds import (checked, write_table, build_universe, read_universe, normalize_raw,
                            fetch_stock, raw_daily)
from study_data import SYMBOLS


def test_historical_quotas_and_deterministic_pick():
    first = [f'{600000+i:06}' for i in range(300)]
    second = [f'{i+1:06}' for i in range(500)]
    u = build_universe(first, second, first[-24:])
    assert list(u.columns) == ['symbol', 'source', 'v4']
    assert len(u) == u.symbol.nunique() == 200
    assert u.source.value_counts().to_dict() == {'hs300': 75, 'zz500': 125}
    assert set(u[u.v4 == 1].symbol) == set(first[-24:])
    pd.testing.assert_frame_equal(u, build_universe(first[::-1], second[::-1], first[-24:]))
    with pytest.raises(ValueError):
        build_universe(first, second, ['688888'])
    with pytest.raises(ValueError):
        build_universe(first, second[1:] + first[:1], [])


def test_committed_universe_retains_original_symbols():
    f = read_universe()
    assert set(f[f.v4 == 1].symbol) == set(SYMBOLS)
    assert len(set(f.symbol)) == 200


def daily():
    return pd.DataFrame({
        'date':['2024-01-02','2024-01-03'], 'open':[9,10], 'close':[10,10],
        'high':[10,10], 'low':[9,10], 'preclose':[9,10], 'volume':[2000,0],
        'tradestatus':[1,0], 'isST':[0,1]
    })


def test_raw_price_keeps_posted_previous_close_and_suspensions():
    raw = normalize_raw(daily())
    assert raw.volume.tolist() == [2000,0]
    assert raw.date.iloc[0] == pd.Timestamp('2024-01-02')
    assert raw.tradestatus.tolist() == [1,0]
    assert raw.isST.tolist() == [0,1]


@pytest.mark.parametrize('field,value', [('date','2024-01-03'),('preclose',0),('open',11),
                                          ('volume',-1),('isST',None),('tradestatus',2)])
def test_invalid_raw_raises(field,value):
    df = daily()
    df.loc[0,field] = value
    with pytest.raises(ValueError):
        normalize_raw(df)


def test_checksum_and_range(tmp_path):
    path = tmp_path/'600000.csv'
    write_table(path, normalize_raw(daily()), 'test')
    assert checked(path).attrs['source']=='test'
    path.write_bytes(path.read_bytes()+b"\n")
    with pytest.raises(ValueError,match='校验'):
        checked(path)


def test_query_uses_unadjusted_prices_and_row_iteration():
    class Result:
        fields = daily().columns.tolist()
        error_code = '0'
        i = -1
        def next(self):
            self.i += 1
            return self.i < 2
        def get_row_data(self):
            return daily().iloc[self.i].tolist()

    class BS:
        @staticmethod
        def query_history_k_data_plus(symbol, fields, **kwargs):
            assert symbol=='sh.600000' and kwargs['adjustflag']=='3'
            return Result()
    raw = raw_daily('600000', BS)
    assert len(raw) == 2


def test_explicit_missing_or_stale_series_raises(monkeypatch):
    import market
    monkeypatch.setattr(market,'fetch_daily',lambda *a,**kw: normalize_raw(daily()))
    with pytest.raises(ValueError,match='末日'):
        fetch_stock('600000')

def test_stock_code_history_is_one_issuer(monkeypatch):
    import market
    from research.feeds import exchange_code
    assert exchange_code("300114","2025-02-14") == "300114"
    assert exchange_code("300114","2025-02-17") == "302132"
    seen = []
    def read(code, **kwargs):
        seen.append(code)
        return pd.DataFrame({'date':[pd.Timestamp('2026-12-28')]})
    monkeypatch.setattr(market, "fetch_daily", read)
    fetch_stock("300114")
    assert seen == ["302132"]


def test_partial_feed_retry_is_bounded_without_poisoning_next_symbol():
    from research.feeds import retry_feed
    attempts=[]
    def trial():
        attempts.append(1)
        if len(attempts)<2:
            raise RuntimeError("BaoStock 查询失败 10002007")
        return "complete"
    assert retry_feed(trial, attempts=2, pause=0)=="complete"
    with pytest.raises(RuntimeError):
        retry_feed(lambda: trial_bad(), attempts=2,pause=0)


def trial_bad():
    raise RuntimeError("timeout")

def test_exact_session_join_only_closes_on_official_pause():
    from research.feeds import align_tape
    prices = daily().drop(columns=['isST','tradestatus','preclose']).iloc[:1].copy()
    prices['volume'] = prices.volume / 100
    flags = daily()[['date','preclose','isST','tradestatus']].copy()
    flags['preclose'] = flags.preclose.astype(float)
    flags.loc[1,'preclose'] = 9.5
    out = align_tape(prices,flags)
    assert out.close.tolist() == [10,9.5] and out.volume.tolist() == [2000,0]
    flags.loc[1,'tradestatus'] = 1
    with pytest.raises(ValueError):
        align_tape(prices,flags)
    with pytest.raises(ValueError):
        align_tape(prices,flags.iloc[1:])
