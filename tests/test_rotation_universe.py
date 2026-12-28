import pytest

from research.rotation.universe import constituents, read_pool, verified_listings


def item(code="000001"):
    return dict(
        C_FUNDID="159633",
        BUSI_DATE="20231229",
        C_STOCKCODE=code,
        D_TRADINGDAY="2023-12-29 00:00:00",
        C_TDBZ="2",
        L_NUMBER=0,
    )


def test_pcf_rejects_wrong_date_and_duplicates():
    rows = [item(), item("159900")]
    assert constituents("159633", rows, 1) == ["000001"]
    for bad in [dict(BUSI_DATE="20231228"), dict(C_FUNDID="159001"), dict(D_TRADINGDAY="2023-12-31")]:
        with pytest.raises(ValueError):
            constituents("159633", [dict(rows[0], **bad), rows[1]], 1)
    with pytest.raises(ValueError):
        constituents("159633", rows + [item()], 2)


def test_old_pool_and_cash():
    from research.feeds import read_universe

    p = read_pool()
    assert p.symbol.nunique() == len(p) == 2150 and "159900" not in set(p.symbol)
    assert p.symbol.tolist()[:200] == read_universe().symbol.tolist()
    assert p.source.value_counts().to_dict() == {"hs300": 75, "zz500": 125, "159633": 1000, "159532": 950}
    assert {"600190", "000982", "300114"} <= set(p.symbol)


def test_listing_keeps_delisted_and_maps_old_ticker():
    import pandas as pd

    t = pd.DataFrame(
        [
            ["sz.300114", "2010-08-27", "2025-02-17", "1"],
            ["sz.302132", "2010-08-27", "", "1"],
            ["sh.600190", "1999-06-09", "2025-07-25", "1"],
        ],
        columns=["code", "ipoDate", "outDate", "type"],
    )
    result = verified_listings(t, ["300114", "600190"])
    assert result["300114"] == ("2010-08-27", "") and result["600190"][1] == "2025-07-25"
    with pytest.raises(ValueError):
        verified_listings(t, ["000001"])
