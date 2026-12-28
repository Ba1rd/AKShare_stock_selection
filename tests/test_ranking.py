import json

import pytest

from ranking import summarize_ranking


def record(day, score, actual, next_day=None):
    return {
        "date": f"2026-01-{day:02d}",
        "next_date": f"2026-01-{next_day or day + 1:02d}",
        "score": score,
        "actual": actual,
    }


def test_ranks_daily_on_complete_matching_intervals_only():
    # 7 日 C 的下个交易日不同，8 日缺 C，两个日期均不可比较。
    histories = {
        "A": [record(5, .4, 1), record(6, .7, 0), record(7, .9, 0), record(8, .9, 0)],
        "B": [record(5, .3, 0), record(6, .9, 1), record(7, .2, 1), record(8, .2, 1)],
        "C": [record(5, .2, 0), record(6, .8, 1), record(7, .3, 1, next_day=9)],
        "D": [record(5, .1, 0), record(6, .6, 0), record(7, .1, 1), record(8, .1, 1)],
    }
    result = summarize_ranking(histories, top_k=1)
    json.dumps(result, allow_nan=False)
    assert [day["picks"][0]["symbol"] for day in result["daily"]] == ["A", "B"]
    for day in result["daily"]:
        del day["picks"]
    assert result == {
        "dates": 2, "pool_size": 4, "top_k": 1,
        "start": "2026-01-05", "end": "2026-01-06",
        "top_rate": 1.0, "pool_rate": 3 / 8, "lift": 5 / 8,
        "daily": [
            {"date": "2026-01-05", "next_date": "2026-01-06", "top_rate": 1, "pool_rate": .25},
            {"date": "2026-01-06", "next_date": "2026-01-07", "top_rate": 1, "pool_rate": .5},
        ],
    }


def test_cutoff_ties_split_remaining_places_independently_of_stock_order():
    histories = {
        "A": [record(5, .9, 0)],
        "B": [record(5, .6, 0)],
        "C": [record(5, .6, 0)],
        "D": [record(5, .6, 1)],
        "E": [record(5, .4, 1)],
    }
    # B、C、D 平分两个名额，只有 D 上涨，按 2/3 次上涨计入前三名。
    result = summarize_ranking(histories)
    assert result == summarize_ranking(dict(reversed(histories.items())))
    picks = result["daily"][0]["picks"]
    assert [r["symbol"] for r in picks] == ["A", "B", "C", "D"]
    assert [r["weight"] for r in picks] == [1, 2/3, 2/3, 2/3]
    assert picks[-1]["actual"] == 1 and picks[-1]["score"] == .6
    assert result["top_k"] == 3
    assert result["top_rate"] == pytest.approx(2 / 9)
    assert result["pool_rate"] == 2 / 5
    assert result["lift"] == pytest.approx(-8 / 45)
    assert result["daily"][0]["top_rate"] == pytest.approx(2 / 9)


def test_daily_preserves_next_trading_day_and_reports_each_days_own_result():
    histories = {
        "A": [record(9, .7, 0, next_day=12), record(12, .8, 1)],
        "B": [record(9, .5, 1, next_day=12), record(12, .7, 0)],
    }
    result = summarize_ranking(histories, top_k=1)
    for day in result["daily"]:
        del day["picks"]
    assert result["daily"] == [
        {"date": "2026-01-09", "next_date": "2026-01-12", "top_rate": 0, "pool_rate": .5},
        {"date": "2026-01-12", "next_date": "2026-01-13", "top_rate": 1, "pool_rate": .5},
    ]
    assert result["top_rate"] == .5


def test_all_scores_tied_gives_exactly_zero_lift():
    histories = {name: [record(5, .5, int(name == "A"))] for name in "ABCDE"}
    result = summarize_ranking(histories)
    assert result["lift"] == 0
    assert result["top_rate"] == result["pool_rate"] == .2


def test_unknown_outcome_date_is_not_a_comparable_interval():
    histories = {name: [dict(record(5, .5, 1), next_date=None)] for name in "AB"}
    assert summarize_ranking(histories, top_k=1)["dates"] == 0


def test_empty_stock_keeps_the_entire_pool_unevaluable():
    histories = {"A": [record(5, .9, 1)], "B": [record(5, .1, 0)], "C": []}
    assert summarize_ranking(histories, top_k=1) == {
        "dates": 0, "pool_size": 3, "top_k": 1, "daily": [],
        "start": None, "end": None,
        "top_rate": None, "pool_rate": None, "lift": None,
    }


@pytest.mark.parametrize("symbols, k", [
    ("", 1), ("A", 1), ("AB", 0), ("AB", -1), ("AB", 2), ("AB", 3), ("AB", 1.5),
])
def test_requires_a_nonempty_strict_subset_even_without_data(symbols, k):
    with pytest.raises(ValueError):
        summarize_ranking({symbol: [] for symbol in symbols}, top_k=k)
