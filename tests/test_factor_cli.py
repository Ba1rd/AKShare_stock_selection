import pytest

import akshare_nextday_prob as cli
import evaluate_predictor as batch
import market
from predictor import Predictor


def test_single_cli_reports_evidence_and_model(monkeypatch, tmp_path, capsys):
    replies = iter(["600000", "20260430"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "fetch_daily", market.demo_history)
    monkeypatch.setattr(cli, "load_context", lambda end, mode: market.load_context(end, "demo"))
    assert cli.main(["--model", "price@35"]) == 0
    stdout = capsys.readouterr().out
    for text in ("price@35", "量比", "沪深300", "510050", "510300", "510500", "512100"):
        assert text in stdout
    assert "price@35" in (tmp_path / "logs/query.log").read_text(encoding="utf8")


def test_batch_matches_the_same_full_day_model(monkeypatch, tmp_path):
    monkeypatch.setattr(market, "fetch_daily", market.demo_history)
    ctx = market.load_context("20260330", "demo")
    monkeypatch.setattr(market, "load_context", lambda *args: ctx)
    path = tmp_path / "list.txt"
    path.write_text("000001\n", encoding="utf8")
    result = batch.run_evaluation(1, 3, from_file=path, end_date="20260330", model="full@35")
    f = Predictor("full", .35).add_features(market.demo_history("000001", "20260330"), ctx)
    assert result == batch.walk_forward(f, 3)
    with pytest.raises(SystemExit):
        batch.main(["--model", "full@55"])
