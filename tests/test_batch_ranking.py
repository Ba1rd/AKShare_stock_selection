import pandas as pd
import pytest

import evaluate_predictor as evaluator
import market


@pytest.fixture
def codes(tmp_path):
    path = tmp_path / "codes.txt"
    path.write_text("000001\n600000\n601088\n000001\n", encoding="utf-8")
    return path


def alternating_prices(symbol, *, end_date=None):
    days = pd.bdate_range("2025-01-06", periods=45)
    offset = int(symbol != "000001")
    close = [10 + (i + offset) % 2 for i in range(len(days))]
    bars = pd.DataFrame({"date": days, "close": close})
    return bars if end_date is None else bars[bars.date <= pd.Timestamp(end_date)]


def test_cli_ranks_only_outcomes_known_by_requested_date(codes, monkeypatch, capsys):
    monkeypatch.setattr(market, "fetch_daily", alternating_prices)
    evaluator.main(["--file", str(codes), "--end", "20250306", "--periods", "1", "--top-k", "1"])
    # 3 月 6 日只有 000001 上涨。若误用 3 月 7 日结果，全池上涨率会变成 2/3。
    output = capsys.readouterr().out
    assert "总样本数 3" in output
    assert "2025-03-05" in output
    assert "前 1 名次日上涨率 100.00%" in output
    assert "全池次日上涨率 33.33%" in output
    assert "+66.67 个百分点" in output


def test_ranking_uses_only_the_sampled_stocks(codes, monkeypatch):
    monkeypatch.setattr(market, "fetch_daily", alternating_prices)
    result = evaluator.run_evaluation(2, 2, from_file=codes, top_k=1)
    assert result["count"] == 4
    rank = result["ranking"]
    assert rank["pool_size"] == 2
    assert rank["dates"] == 2
    assert rank["pool_rate"] == .5
    assert rank["daily"][-1]["next_date"] == "2025-03-07"


@pytest.mark.parametrize("problem", ["error", "short", "stale"])
def test_unavailable_stock_blocks_ranking_without_erasing_other_results(
    problem, codes, monkeypatch, capsys
):
    def fetch(symbol):
        bars = alternating_prices(symbol)
        if symbol != "000001":
            return bars
        if problem == "error":
            raise RuntimeError("行情不可用")
        if problem == "short":
            return bars.tail(20)
        bars.attrs["stale"] = True
        return bars

    monkeypatch.setattr(market, "fetch_daily", fetch)
    result = evaluator.run_evaluation(3, 1, from_file=codes, top_k=1)
    assert result["count"] >= 2
    rank = result["ranking"]
    assert rank["pool_size"] == 3
    assert rank["dates"] == 0
    assert rank["top_rate"] is rank["pool_rate"] is rank["lift"] is None
    output = capsys.readouterr().out
    assert "000001" in output and "无可比较" in output
    assert "全池次日上涨率" not in output


@pytest.mark.parametrize("options", [
    ["--end", "20250229"], ["--end", "2025-03-06"], ["--end", "20171231"],
    ["--end", "29991231"], ["--top-k", "0"], ["--top-k", "3"],
    ["--stocks", "2", "--top-k", "2"],
])
def test_invalid_options_rejected_before_fetching(codes, monkeypatch, capsys, options):
    def unexpected_fetch(*args, **kwargs):
        pytest.fail("参数无效时不应请求行情")

    monkeypatch.setattr(market, "fetch_daily", unexpected_fetch)
    with pytest.raises(SystemExit) as exc:
        evaluator.main(["--file", str(codes), *options])
    assert exc.value.code == 2
    assert ("截止日" if "--end" in options else "股票池") in capsys.readouterr().err
