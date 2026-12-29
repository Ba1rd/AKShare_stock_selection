import csv

import numpy as np
import pandas as pd
import pytest

from research.rotation import leaders
from research.rotation.execution import Tape
from research.rotation.universe import read_pool
from study_data import DOCS


def test_sector_file_covers_every_listed_symbol_preserving_frozen_codes():
    path = DOCS / "v7-industries.csv"
    assert path.is_file()
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [r["symbol"] for r in rows] == list(read_pool().symbol)
    assert {r["date"] for r in rows} == {"2026-12-29"}
    mapped = {r["symbol"]: r["industry"] for r in rows if r["industry"]}
    assert len(mapped) == 2129 and len(set(mapped.values())) == 31
    assert "000016" not in mapped  # 已摘牌
    assert mapped["300114"] == "国防军工"  # 当前挂牌代码为 302132
    assert mapped["002212"] == "计算机"


def panel():
    symbols = (
        "000001",
        "600000",
        "600015",
        "600036",
        "601398",
        "601658",
        "000977",
        "002415",
        "300454",
        "600570",
        "002212",
        "300114",
    )
    dates = tuple(pd.bdate_range(end="2026-12-28", periods=21).strftime("%Y-%m-%d"))
    p = np.full((len(dates), len(symbols)), 1000, dtype="i4")
    flags = np.zeros_like(p, dtype=bool)
    tape = Tape(dates, symbols, p.copy(), p.copy(), p.copy(), ~flags, flags.copy(), flags.copy())
    x = {k: np.zeros_like(p, dtype=float) for k in ("r1", "r5", "r20", "streak")}
    x["observable"] = ~flags
    x["observable"][-1, 5] = False
    x["r5"][-1] = [0.01, 0.02, 0, -0.01, 0.03, 0.80, 0.04, 0.05, 0.06, 0.07, 0.08, 0.90]
    x["r20"][-1] = [0.10] * 6 + [0.04] * 6
    x["streak"][-1] = [1, 0, 0, 0, 0, 6, 0, 0, 0, 0, 3, 2]
    x["r1"][-1, 10] = 0.10
    return tape, x


def test_rank_observable_stocks_and_keep_small_sector_out_of_heat_only():
    tape, x = panel()
    result = leaders.build(tape, x, len(tape.dates) - 1)
    assert leaders.names()["300114"] == "中航成飞"
    assert result["coverage"] == 12
    top, second = result["sectors"]
    assert (top["name"], top["leader"], top["count"]) == ("计算机", "天融信", 5)
    assert top["r5"] == pytest.approx(0.06)
    assert top["r20"] == pytest.approx(0.04)
    assert top["score"] == pytest.approx(82.5)
    assert second["breadth"] == pytest.approx(0.6)
    assert second["score"] == pytest.approx(70)
    first, other = result["leaders"]
    assert first == dict(code="002212", name="天融信", industry="计算机", streak=3, r1=0.10, r5=0.08)
    assert other["code"] == "302132" and other["streak"] == 2


def test_present_classification_never_applied_to_prior_signal_dates():
    tape, x = panel()
    with pytest.raises(ValueError):
        leaders.build(tape, x, 1)


def noon_quotes(tape):
    rows = []
    for s in tape.symbols:
        cap = 12 if s.startswith("30") else 11
        last = cap if s in ("002212", "000001", "300114", "601658") else 10
        rows.append(
            dict(
                symbol=s,
                code="302132" if s == "300114" else s,
                kind="stock",
                prev=10,
                qq_prev=10,
                last=last,
                qq_last=last,
                qq_limit_up=cap,
                volume=10000,
                status="00",
                isST=int(s == "601658"),
                quote_time="2026-12-29 11:30:00",
                qq_time="2026-12-29 11:37:03",
                bid=last,
                bid_size=100,
                ask_size=100 if s == "000001" else 0,
            )
        )
    return pd.DataFrame(rows)


def test_noon_rolls_four_and_nineteen_sessions_and_requires_an_outstanding_bid(tmp_path):
    tape, x = panel()
    tape.close[-4, 10], tape.close[-5, 10] = 1100, 900
    tape.close[-19, 10], tape.close[-20, 10] = 1100, 1100
    path = tmp_path / "noon.csv"
    noon_quotes(tape).iloc[::-1].to_csv(path, index=False)
    result = leaders.intraday(tape, x, path)
    assert (result["date"], result["time"], result["count"]) == ("2026-12-29", "11:30:00", 11)
    assert [(r["code"], r["streak"]) for r in result["leaders"]] == [("002212", 4), ("302132", 3)]
    assert result["leaders"][0]["r5"] == pytest.approx(0.21)
    assert result["sectors"][0]["r20"] == pytest.approx(0.03958)
    assert x["streak"][-1, 10] == 3


@pytest.mark.parametrize(
    "key,value",
    [
        ("quote_time", "2026-12-29 11:29:00"),
        ("qq_time", "2026-12-29 13:00:01"),
        ("qq_last", 10.9),
        ("qq_prev", 9.99),
        ("qq_limit_up", 10.90),
        ("code", "002001"),
    ],
)
def test_noon_rejects_stale_or_unconfirmed_quotes(tmp_path, key, value):
    tape, x = panel()
    quotes = noon_quotes(tape).astype(object)
    quotes.loc[10, key] = value
    path = tmp_path / "noon.csv"
    quotes.to_csv(path, index=False)
    with pytest.raises(ValueError):
        leaders.intraday(tape, x, path)


def test_flat_five_session_return_does_not_inflate_breadth_after_compounding():
    tape, x = panel()
    # 实际收盘路径 444、447、450、446、446、444 分，连乘产生双精度舍入尾差。
    x["r5"][-1, 2] = 2.220446049250313e-16
    banks = next(s for s in leaders.build(tape, x, -1)["sectors"] if s["name"] == "银行")
    assert banks["breadth"] == pytest.approx(0.6)


def test_noon_rejects_a_partial_or_duplicated_snapshot(tmp_path):
    tape, x = panel()
    rows = noon_quotes(tape)
    path = tmp_path / "noon.csv"
    for quotes in (rows.iloc[1:], pd.concat([rows, rows.iloc[:1]])):
        quotes.to_csv(path, index=False)
        with pytest.raises(ValueError):
            leaders.intraday(tape, x, path)
