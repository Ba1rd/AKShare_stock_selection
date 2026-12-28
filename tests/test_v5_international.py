import numpy as np
import pandas as pd
import pytest

from research.international import aligned, stats, rolling, phase_asof
from research.world_data import vintage_means


def test_foreign_close_is_lagged_across_long_break_and_never_forward_filled():
    p = pd.Series(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        index=pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-05", "2026-06-08", "2026-06-09"]),
    )
    f = pd.Series(
        [1.0, 1.1, 1.3, 1.4, 2.0, 3.0],
        index=pd.to_datetime(
            ["2026-05-29", "2026-06-01", "2026-06-02", "2026-06-03", "2026-06-05", "2026-06-09"]
        ),
    )
    a = aligned(p, f)
    assert a["known"].iloc[1] == pytest.approx(0.1)
    assert a["known"].iloc[2] == pytest.approx(1.4 / 1.1 - 1)
    assert a["known"].iloc[3] == pytest.approx(2 / 1.4 - 1)
    assert np.isnan(a["known"].iloc[4]) and np.isnan(a["same"].iloc[3])
    assert a["same"].iloc[-1] == pytest.approx(0.5)
    pd.testing.assert_series_equal(aligned(p, f.iloc[:-1]).known, a.known)
    with pytest.raises(ValueError):
        aligned(p, pd.concat([f, f.tail(1)]))


def test_correlations_use_returns_valid_pairs_and_explicit_sparse_windows():
    x = np.arange(65)
    a = pd.DataFrame({"cn": x, "known": -x.astype(float)}, index=pd.bdate_range("2026-01-01", periods=65))
    a.loc[a.index[2], "known"] = np.nan
    assert stats(a, "known")["pearson"] == pytest.approx(-1)
    assert stats(a, "known")["n"] == 64
    assert stats(a.iloc[:11], "known")["pearson"] is None
    assert stats(a.assign(cn=1), "known")["spearman"] is None
    r = rolling(a, "known", 60)
    assert r.iloc[:60].isna().all() and r.iloc[60] == pytest.approx(-1)
    assert stats(a, "known", 120)["pearson"] is None


def observations():
    return pd.DataFrame(
        [
            dict(version=v, year=y, gdp=10 - (y - 1990) / 10, deflator=(y - 1990) / 10)
            for v in ["202007", "202201"]
            for y in range(1990, 2020)
        ]
    )


def test_uses_released_archive_only_from_following_month_and_validates_continuity():
    df = observations()
    dates = pd.to_datetime(["2020-07-31", "2020-08-01", "2022-01-31", "2022-02-01"])
    df.loc[df.version == "202201", "gdp"] *= -1
    a = phase_asof(dates, vintage_means(df))
    assert a.iloc[0].phase == "未知"
    assert a.iloc[1].phase == "增长偏弱·通胀偏高"
    assert a.iloc[-1].phase == "增长偏强·通胀偏高"
    assert a.iloc[2].gdp_10m30 == pytest.approx(-1)
    with pytest.raises(ValueError):
        vintage_means(df.drop(index=3))
    with pytest.raises(ValueError):
        vintage_means(df.assign(year=df.year + 1))
