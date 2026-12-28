from datetime import date, datetime, timezone

import akshare as ak
import pandas as pd
import pytest

import akshare_nextday_prob as cli
import market


def unavailable(**kwargs):
    raise TimeoutError("no response")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(ak, "stock_zh_a_hist", unavailable)
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", unavailable)


def tx_frame():
    return pd.DataFrame({
        "date": [date(2025, 12, 31), date(2026, 1, 5)],
        "open": [11.93, 12.05], "close": [12.02, 11.40],
        "high": [12.03, 12.06], "low": [11.72, 11.38],
        "volume": [82445900.0, 122284300.0], "turnover": [0.0025, 0.0037],
        "amount": [1016605900.0, 1459886400.0],
    })


@pytest.mark.parametrize("kwargs", [
    {"symbol": "00001"}, {"symbol": "０00001"}, {"symbol": "900001"},
    {"symbol": "sh600000"}, {"symbol": 600000}, {"symbol": "399001"},
    {"end_date": "20260229"}, {"start_date": "2025111"},
    {"end_date": "2025-12-31"}, {"start_date": "20260101", "end_date": "20251231"},
    {"adjust": "invalid"},
])
def test_invalid_request_fails_before_download(kwargs):
    with pytest.raises(ValueError):
        cli.fetch_daily(**({"symbol": "600000"} | kwargs))


@pytest.mark.parametrize("utc, expected", [
    ("2026-01-05T06:59:59", date(2026, 1, 2)),
    ("2026-01-05T07:00:00", date(2026, 1, 5)),
    ("2026-01-11T10:00:00", date(2026, 1, 9)),
])
def test_last_possible_close_uses_shanghai_time(monkeypatch, utc, expected):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(utc).replace(tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(market, "datetime", Clock)
    assert market.latest_close_date() == expected


@pytest.mark.parametrize("code", ["sh600000", "sz000001", "sh689009", "sz302132", "bj920001"])
def test_normalizes_exchange_and_volume_and_dates(monkeypatch, code):
    def download(symbol, start_date, end_date, adjust):
        assert (symbol, start_date, end_date, adjust) == (code, "20251231", "20260105", "hfq")
        raw = tx_frame().iloc[[1, 0, 0]].reset_index(drop=True)
        raw.loc[1, "close"] = 11.99
        raw.loc[3] = raw.loc[0]
        raw.loc[3, "date"] = date(2026, 1, 6)
        raw.loc[4] = raw.loc[0]
        raw.loc[4, "date"] = date(2025, 12, 30)
        return raw

    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", download)
    monkeypatch.setattr(market, "latest_close_date", lambda: date(2026, 1, 5))
    history = market.fetch_daily(code[2:], "20251231", "20260108")
    assert history.attrs["source"] == "腾讯证券"
    assert list(history.columns) == ["date", "open", "close", "high", "low", "volume"]
    assert history.date.tolist() == [pd.Timestamp("2025-12-31"), pd.Timestamp("2026-01-05")]
    assert history.close.tolist() == [12.02, 11.40]
    assert history.volume.tolist() == [824459, 1222843]


def test_eastmoney_fallback_keeps_lots_and_requested_cutoff(monkeypatch):
    def download(symbol, period, start_date, end_date, adjust):
        assert (symbol, period, end_date, adjust) == ("600000", "daily", "20251231", "")
        return pd.DataFrame({
            "日期": ["2025-12-31", "2026-01-05"], "股票代码": ["600000", "600000"],
            "开盘": [12.35, 12.47], "收盘": ["12.44", "11.82"],
            "最高": [12.45, 12.48], "最低": [12.14, 11.80],
            "成交量": [824459, 1222843],
        })

    monkeypatch.setattr(ak, "stock_zh_a_hist", download)
    history = cli.fetch_daily("600000", end_date="20251231", adjust="")
    assert history.attrs["source"] == "东方财富"
    assert history.close.tolist() == [12.44]
    assert history.volume.tolist() == [824459]


@pytest.mark.parametrize("raw", [
    pd.DataFrame(), tx_frame().drop(columns="close"),
    tx_frame().assign(close=float("nan")), tx_frame().assign(high=float("inf")),
    tx_frame().assign(volume=-1), tx_frame().assign(low=14), tx_frame().assign(date="bad"),
    tx_frame().assign(date=date(2027, 1, 1)),
])
def test_unusable_real_data_never_becomes_a_demo(monkeypatch, raw):
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: raw)
    with pytest.raises(RuntimeError, match="行情"):
        cli.fetch_daily("600000", end_date="20260105")


def test_network_failure_reports_real_sources():
    with pytest.raises(RuntimeError, match="腾讯证券.*东方财富"):
        cli.fetch_daily("600000")


def test_demo_is_stable_on_overlapping_dates_and_has_valid_bars():
    first = market.demo_history("600000", "20251231").set_index("date")
    second = market.demo_history("600000", "20260111").set_index("date")
    overlap = first.index.intersection(second.index)
    assert len(overlap) >= 230 and len(second) >= 240
    pd.testing.assert_frame_equal(first.loc[overlap], second.loc[overlap])
    assert second.attrs["source"] == "离线演示"
    assert second.index[-1] == pd.Timestamp("2026-01-09")
    assert (second[["open", "close"]].min(axis=1) >= second.low).all()
    assert (second[["open", "close"]].max(axis=1) <= second.high).all()
    assert (second > 0).all().all()
    assert second.close.nunique() > 100
    assert not second.close.equals(market.demo_history("000001", "20260111").set_index("date").close)


def test_cli_predicts_latest_and_logs_locally(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    replies = iter(["600000", "20260111"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    source = market.demo_history("600000", "20260111")
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: source)
    assert cli.main() == 0
    result = capsys.readouterr().out
    assert "后复权" in result
    assert "2026-01-09" in result and "未校准" in result and "600000" in result
    log = (tmp_path / "logs" / "query.log").read_text(encoding="utf-8")
    assert "600000" in log and "2026-01-09" in log and "score=" in log


def test_cli_refuses_to_use_a_stale_feature_day(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    replies = iter(["600000", "20260111"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    source = market.demo_history("600000", "20260111")
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: source)
    add_features = cli.Predictor.add_features
    monkeypatch.setattr(cli.Predictor, "add_features", lambda self, raw, context=None: add_features(self, raw, context).iloc[:-1])
    assert cli.main() != 0
    assert "最新" in capsys.readouterr().err
    assert not (tmp_path / "logs" / "query.log").exists()


def test_numeric_dates_are_not_misread_as_epoch_nanoseconds(monkeypatch):
    raw = tx_frame().assign(date=20260105)
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: raw)
    with pytest.raises(RuntimeError, match="行情日期"):
        cli.fetch_daily("600000", start_date="19690101", end_date="20260105")


def test_missing_payload_reports_an_unavailable_source(monkeypatch):
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: None)
    with pytest.raises(RuntimeError, match="行情"):
        cli.fetch_daily("600000", end_date="20260105")


def test_rejects_returned_dataframe_when_stock_code_column_disagrees(monkeypatch):
    raw = pd.DataFrame({
        "日期": ["2025-12-31"], "股票代码": ["600001"],
        "开盘": [12.35], "收盘": [12.44], "最高": [12.45], "最低": [12.14],
        "成交量": [824459],
    })
    monkeypatch.setattr(ak, "stock_zh_a_hist", lambda **kwargs: raw)
    with pytest.raises(RuntimeError, match="股票代码"):
        market.fetch_daily("600000", end_date="20251231")


def test_duplicate_columns_make_the_feed_ambiguous(monkeypatch):
    raw = pd.concat([tx_frame(), tx_frame().close], axis=1)
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: raw)
    with pytest.raises(RuntimeError, match="字段"):
        market.fetch_daily("600000", end_date="20260105")


def sample_feed(last_day, size, volume):
    return pd.DataFrame({
        "date": pd.bdate_range(end=last_day, periods=size),
        "open": 10, "close": [10 + i % 2 for i in range(size)], "high": 11,
        "low": 9, "volume": volume,
    })


@pytest.mark.parametrize("size, last_day", [(2, "2026-01-09"), (41, "2026-01-02")])
def test_incomplete_or_old_primary_uses_complete_single_feed(monkeypatch, size, last_day):
    primary = sample_feed(last_day, size, 12500)
    alternate = sample_feed("2026-01-09", 41, 220)
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: primary)
    monkeypatch.setattr(ak, "stock_zh_a_hist", lambda **kwargs: alternate)
    history = market.fetch_daily("000001", "20250101", "20260109")
    assert history.attrs["source"] == "东方财富"
    assert len(history) == 41 and history.volume.eq(220).all()
    assert history.attrs["stale"] is False


@pytest.mark.parametrize("start, size", [("20250101", 41), ("20260101", 2)])
def test_four_calendar_days_and_short_requests_avoid_unneeded_fallback(monkeypatch, start, size):
    def forbidden(**kwargs):
        pytest.fail("备用源不应接到请求")

    primary = sample_feed("2026-01-05", size, 12500)
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: primary)
    monkeypatch.setattr(ak, "stock_zh_a_hist", forbidden)
    monkeypatch.setattr(market, "latest_close_date", lambda: date(2026, 1, 9))
    history = market.fetch_daily("000001", start, "20260112")
    assert history.attrs["stale"] is False


@pytest.mark.parametrize("size, last_day", [(2, "2026-01-09"), (100, "2025-12-31")])
def test_older_trainable_primary_beats_too_short_or_older_alternate(monkeypatch, size, last_day):
    primary = sample_feed("2026-01-02", 41, 12500)
    alternate = sample_feed(last_day, size, 220)
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: primary)
    monkeypatch.setattr(ak, "stock_zh_a_hist", lambda **kwargs: alternate)
    history = market.fetch_daily("000001", "20250101", "20260109")
    assert history.attrs["source"] == "腾讯证券"
    assert history.attrs["stale"] is True
    assert len(history) == 41 and history.volume.eq(125).all()


def test_cli_warns_when_secondary_fails_and_only_old_primary_is_available(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    replies = iter(["000001", "20260109"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    primary = sample_feed("2026-01-02", 41, 12500)
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: primary)
    assert cli.main() == 0
    printed = capsys.readouterr()
    assert "2026-01-02" in printed.out
    assert "停牌" in printed.err and "延迟" in printed.err


def test_display_quotes_request_unadjusted_last_140_dates_and_preserve_provider(monkeypatch):
    training = sample_feed("2025-07-18", 143, 130)
    training.attrs["source"] = "腾讯证券"

    def eastmoney(symbol, period, start_date, end_date, adjust):
        assert (symbol, period, start_date, end_date, adjust) == (
            "600000", "daily", "20250106", "20250718", ""
        )
        return sample_feed("2025-07-18", 140, 220).assign(close=9.99)

    monkeypatch.setattr(ak, "stock_zh_a_hist", eastmoney)
    bars = market.fetch_quotes("600000", training)
    assert bars.attrs["source"] == "东方财富"
    assert len(bars) == 140 and bars.close.eq(9.99).all()
    assert training.attrs["source"] == "腾讯证券" and len(training) == 143


@pytest.mark.parametrize("failure", ["missing", "different_day", "empty", "network"])
def test_display_quotes_require_exact_training_dates(monkeypatch, failure):
    training = sample_feed("2025-07-18", 60, 230)
    if failure == "empty":
        training = training.iloc[:0]
    elif failure == "missing":
        monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: training.drop(index=31))
    elif failure == "different_day":
        shifted = training.copy()
        shifted.loc[30, "date"] += pd.Timedelta(days=1)
        monkeypatch.setattr(ak, "stock_zh_a_hist_tx", lambda **kwargs: shifted)
    with pytest.raises(RuntimeError):
        market.fetch_quotes("000001", training)
