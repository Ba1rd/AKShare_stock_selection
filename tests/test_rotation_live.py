"""模拟行情端点原文，测试解析、报价时间、按日合并与缓存。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json

import pytest


def stamp(value="2026-12-29 10:00:00"):
    return datetime.fromisoformat(value)


def packet(code, value="10.50", when="2026-12-29 10:00:00", source="sina",
           name="股票", bid_size=100, ask_size=0, volume=3000):
    if source == "sina":
        fields = [name, "10", "10", value, "11", "9", value, "0", str(volume), "40000"]
        fields += [str(bid_size)] + ["0"] * 9 + [str(ask_size)] + ["0"] * 9 + when.split() + ["00"]
        return f'var hq_str_{code}="{",".join(fields)}";\n'
    fields = ["0"] * 50
    fields[1:7] = [name, code[2:], value, "10", "10", str(volume)]
    fields[9:11] = [value, str(bid_size)]
    fields[20] = str(ask_size)
    fields[30] = stamp(when).strftime("%Y%m%d%H%M%S")
    fields[33:35] = ["11", "9"]
    fields[47:49] = ["11", "9"]
    return f'v_{code}="{"~".join(fields)}";\n'


POOL = {f"sz0000{i:02}": "银行" if i <= 5 else "计算机" for i in range(1, 11)}


def feed(source="sina", when="2026-12-29 10:00:00", changes=None):
    text = packet("sh000300", "10.01", when, source, name="沪深300")
    for n, code in enumerate(POOL):
        value = ("11", "10", "9.50", "11", "10", "10.01", "10", "10", "10", "10")[n]
        settings = dict(value=value, when=when, name=f"样本{n}", ask_size=5 if n == 3 else 0)
        settings.update((changes or {}).get(code, {}))
        text += packet(code, source=source, **settings)
    return text.encode("gb18030")


@pytest.mark.parametrize("source", ["sina", "qq"])
def test_real_format_highlights_only_sealed_stocks_and_uses_equal_weighted_returns(source):
    from research.rotation import live
    view = live.summarize(feed(source), source, POOL, stamp())
    assert view["as_of"] == "2026-12-29 10:00:00"
    assert view["index"]["r1"] == pytest.approx(.001)
    assert (view["count"], view["up"], view["flat"], view["down"]) == (10, 3, 6, 1)
    assert [r["code"] for r in view["leaders"]] == ["000001"]
    assert view["quotes"]["000003"]["r1"] == pytest.approx(-.05)
    assert view["sectors"][0]["name"] == "银行"
    assert view["sectors"][0]["r1"] == pytest.approx(.03)
    assert view["sectors"][0]["breadth"] == .4
    assert view["sectors"][0]["leader"] == "样本0"
    assert view["sectors"][1]["r1"] == pytest.approx(.0002)
    json.dumps(view, allow_nan=False)


@pytest.mark.parametrize("change", [
    {"value": "NaN"}, {"value": "inf"}, {"value": "11.01"}, {"value": "10.001"},
    {"when": "2026-12-28 10:00:00"}, {"when": "2026-12-29 10:00:45"},
    {"when": "2026-12-29 09:50:00"}, {"name": "*ST样本"}, {"volume": 0},
])
def test_anomalies_never_join_the_fresh_cross_section(change):
    from research.rotation import live
    view = live.summarize(feed(changes={"sz000001": change}), "sina", POOL, stamp())
    assert view["count"] == 9 and "000001" not in view["quotes"] and not view["leaders"]


def test_bad_index_duplicate_and_inadequate_coverage_are_rejected():
    from research.rotation import live
    for raw in (
        feed().split(b"\n", 1)[1],
        feed() + feed(),
        feed().replace(b"10.01", b"nan", 1),
        feed(changes={code: {"volume": 0} for code in list(POOL)[:4]}),
    ):
        with pytest.raises(ValueError):
            live.summarize(raw, "sina", POOL, stamp())


def test_frozen_directory_excludes_delisted_and_applies_exchange_code_changes():
    from research.rotation import live
    codes = live.directory()
    assert len(codes) == 2129
    assert "sz302132" in codes and "sz300114" not in codes
    assert codes["sz000001"] == "银行"


@pytest.mark.parametrize("now, quote, session, stale", [
    ("2026-12-29 10:00:02", "2026-12-29 10:00:00", "交易中", False),
    ("2026-12-29 10:09:02", "2026-12-29 10:00:00", "交易中", True),
    ("2026-12-29 12:10:02", "2026-12-29 11:30:00", "午休", False),
    ("2026-12-29 12:10:02", "2026-12-29 10:00:00", "午休", True),
    ("2026-12-29 13:00:01", "2026-12-29 11:30:00", "交易中", True),
    ("2026-12-29 19:00:00", "2026-12-29 15:00:00", "已收盘", False),
    ("2026-12-30 08:45:00", "2026-12-29 15:00:00", "盘前", True),
    ("2026-12-26 13:30:00", "2026-12-25 15:00:00", "休市", True),
])
def test_freshness_uses_market_time_not_http_response_time(now, quote, session, stale, monkeypatch):
    from research.rotation import live
    monkeypatch.setattr(live, "clock", lambda: stamp(now))
    monkeypatch.setattr(live, "directory", lambda: POOL)
    monkeypatch.setattr(live, "download", lambda src, keys: feed(src, quote))
    data = live.Feed().snapshot()
    assert data["session"] == session and data["stale"] is stale
    assert data["ok"] and data["as_of"] == quote


def test_midday_and_postclose_provider_heartbeats_do_not_advance_the_tape(monkeypatch):
    from research.rotation import live
    now = stamp("2026-12-29 12:10:00")
    raw = feed("qq", "2026-12-29 12:09:00")
    result = live.summarize(raw, "qq", POOL, now)
    assert result["as_of"] == "2026-12-29 11:30:00"


def test_cache_is_shared_then_retries_whole_source_without_merging_errors(monkeypatch):
    from research.rotation import live
    now = [stamp()]
    responses = iter([feed(), b"bad", feed("qq", "2026-12-29 10:01:05")])

    def download(*args):
        return next(responses)

    monkeypatch.setattr(live, "clock", lambda: now[0])
    monkeypatch.setattr(live, "download", download)
    monkeypatch.setattr(live, "directory", lambda: POOL)
    store = live.Feed()
    with ThreadPoolExecutor(5) as pool:
        batch = list(pool.map(lambda _: store.snapshot(), range(5)))
    assert all(view == batch[0] for view in batch)
    assert batch[0]["source"] == "新浪财经" and batch[0]["ok"] and not batch[0]["stale"]
    now[0] += timedelta(seconds=65)
    current = store.snapshot()
    assert current["source"] == "腾讯财经" and not current["stale"]
    assert current["fetched_at"] == "2026-12-29 10:01:05"

    def offline(*args):
        raise OSError("do not expose transport internals")

    monkeypatch.setattr(live, "download", offline)
    now[0] += timedelta(minutes=3)
    old = store.snapshot()
    assert old["stale"] and old["ok"] and old["as_of"] == current["as_of"]
    assert old["fetched_at"] == current["fetched_at"] and old["message"]
    empty = live.Feed().snapshot()
    assert empty["stale"] and not empty["ok"] and empty["index"] is None
    assert not empty["quotes"] and "internals" not in str(empty)
    json.dumps(empty, allow_nan=False)


def test_missing_row_is_distinct_from_reported_suspension():
    from research.rotation import live
    incomplete = b"\n".join(feed().splitlines()[:-1])
    with pytest.raises(ValueError):
        live.summarize(incomplete, "sina", POOL, stamp())


def test_lunch_cache_wakes_at_the_resume_boundary(monkeypatch):
    from research.rotation import live
    now = [stamp("2026-12-29 12:59:38")]
    responses = iter([feed(when="2026-12-29 11:30:00"), feed(when="2026-12-29 13:00:01")])
    monkeypatch.setattr(live, "clock", lambda: now[0])
    monkeypatch.setattr(live, "directory", lambda: POOL)
    monkeypatch.setattr(live, "download", lambda *args: next(responses))
    store = live.Feed()
    assert store.snapshot()["refresh_seconds"] == 22
    now[0] += timedelta(seconds=23)
    afternoon = store.snapshot()
    assert afternoon["as_of"] == "2026-12-29 13:00:01" and afternoon["session"] == "交易中"


def test_another_tab_schedules_next_poll_when_shared_cache_expires(monkeypatch):
    from research.rotation import live
    now = [stamp()]
    monkeypatch.setattr(live, "clock", lambda: now[0])
    monkeypatch.setattr(live, "directory", lambda: POOL)
    monkeypatch.setattr(live, "download", lambda *args: feed())
    store = live.Feed()
    assert store.snapshot()["refresh_seconds"] == 60
    now[0] += timedelta(seconds=35)
    assert store.snapshot()["refresh_seconds"] == 25


def test_older_source_does_not_replace_recent_cache_and_new_day_is_entirely_new(monkeypatch):
    from research.rotation import live
    now = [stamp()]
    monkeypatch.setattr(live, "clock", lambda: now[0])
    monkeypatch.setattr(live, "directory", lambda: POOL)
    store = live.Feed()
    monkeypatch.setattr(live, "download", lambda *args: feed())
    previous = store.snapshot()
    now[0] += timedelta(seconds=62)
    monkeypatch.setattr(live, "download", lambda src, keys: feed(src, "2026-12-29 09:55:40"))
    old = store.snapshot()
    assert old["stale"] and old["as_of"] == previous["as_of"] and old["fetched_at"] == previous["fetched_at"]
    now[0] = stamp("2026-12-30 10:01:30")
    monkeypatch.setattr(live, "download", lambda src, keys: feed(src, str(now[0]), {"sz000001":{"volume":0}}))
    new = store.snapshot()
    assert new["as_of"] == str(now[0]) and not new["stale"] and "000001" not in new["quotes"]


def test_weekday_without_todays_quotes_never_claims_market_is_open(monkeypatch):
    from research.rotation import live
    monkeypatch.setattr(live, "clock", lambda: stamp("2026-10-01 10:31:00"))
    monkeypatch.setattr(live, "directory", lambda: POOL)
    monkeypatch.setattr(live, "download", lambda src, codes: feed(src, "2026-09-30 15:00:00"))
    day = live.Feed().snapshot()
    assert day["stale"] and day["session"] != "交易中"


def test_active_market_refreshes_before_the_oldest_quote_expires(monkeypatch):
    from research.rotation import live
    monkeypatch.setattr(live, "clock", lambda: stamp("2026-12-29 10:01:00"))
    monkeypatch.setattr(live, "directory", lambda: POOL)
    monkeypatch.setattr(live, "download", lambda src, codes: feed(src))
    newest = live.Feed().snapshot()
    assert not newest["stale"] and 0 < newest["refresh_seconds"] <= 30
