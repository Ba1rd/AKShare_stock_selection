import numpy as np
import pandas as pd
import pytest

from research.rotation.reference import expanding, recover_adjusted
from research.scoring import score_prices
from signals import context_frame
from study_data import REFERENCES


def test_exact_scores_despite_pauses_and_imperfect_context():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2021-01-01", periods=156)

    def make():
        return pd.DataFrame(
            dict(
                date=dates,
                close=100 * np.exp(0.02 * rng.standard_normal(156).cumsum()),
                volume=rng.uniform(0, 1000, 156),
            )
        )

    refs = {k: make() for k in REFERENCES}
    refs[list(refs)[-1]] = refs[list(refs)[-1]].drop(index=61)
    ctx = context_frame(refs)
    stocks = make().drop(index=[55, 72, 150, 153])
    start = dates[145]
    pd.testing.assert_frame_equal(
        expanding(stocks, ctx, start=start), score_prices(stocks, ctx, start=start), check_exact=True
    )


def test_empty_history_rejected():
    with pytest.raises(ValueError):
        expanding(
            pd.DataFrame(
                dict(date=pd.date_range("2020-01-02", periods=90), close=[5] * 90, volume=[1] * 90)
            ),
            None,
        )


def test_adjusted_recovery_retains_delisted_dates_and_units():
    d = pd.DataFrame(
        {
            "date": ["2024-01-03", "2024-01-04", "2024-01-05"],
            "tradestatus": [1, 0, 1],
            "volume": [18000, "", 9000],
            "close": [4.0, 4.0, 3.6],
            "open": [4.0, 4.0, 3.8],
            "high": [4.0, 4.0, 4.0],
            "low": [4.0, 4.0, 3.6],
        }
    )
    a = recover_adjusted(d)
    assert a.date.dt.day.tolist() == [3, 5] and a.volume.tolist() == [180, 90]
    d.loc[2, "low"] = -1
    with pytest.raises(ValueError):
        recover_adjusted(d)
