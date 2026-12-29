"""只读市场快照。一次刷新只用一个源、一个交易日，不更新收盘信号或账户。"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, time, timedelta
from functools import lru_cache
from http.client import HTTPException
from math import isfinite
import re
from threading import Lock
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from research.broker import limits
from research.feeds import exchange_code
from study_data import DOCS

SOURCES = {
    "sina": ("新浪财经", "https://hq.sinajs.cn/list=", "https://finance.sina.com.cn/"),
    "qq": ("腾讯财经", "https://qt.gtimg.cn/q=", "https://gu.qq.com/"),
}
INDEX = "sh000300"
SHANGHAI = ZoneInfo("Asia/Shanghai")
OPEN, LUNCH, RESUME, CLOSE = time(9, 30), time(11, 30), time(13), time(15)
MAX_DELAY = timedelta(seconds=90)


def clock():
    return datetime.now(SHANGHAI).replace(tzinfo=None, microsecond=0)


@lru_cache(maxsize=1)
def directory():
    """挂牌代码映射和行业均取展示用的申万快照，剔除已摘牌的空行业记录。"""
    stocks = {}
    with (DOCS / "v7-industries.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row["industry"]:
                continue
            code = exchange_code(row["symbol"], row["date"])
            symbol = ("sh" if code.startswith("6") else "sz") + code
            if not re.fullmatch(r"(?:sh|sz)[036][0-9]{5}", symbol) or symbol in stocks:
                raise ValueError("行情代码无效")
            stocks[symbol] = row["industry"]
    if not stocks:
        raise ValueError("行情池为空")
    return stocks


def download(source, stocks):
    _, url, ref = SOURCES[source]
    ids = [INDEX, *stocks]
    batch_size = 430  # 每批 URL 小于 4 KiB，固定池共发出五个请求。

    def batch(i):
        req = Request(url + ",".join(ids[i:i + batch_size]),
                      headers={"Referer": ref, "User-Agent": "Mozilla/5.0", "Cache-Control": "no-cache"})
        with urlopen(req, timeout=5) as response:
            payload = response.read(512_001)
        if not payload or len(payload) > 512_000:
            raise ValueError("行情批次长度异常")
        return payload

    with ThreadPoolExecutor(max_workers=5) as executor:
        return b"\n".join(executor.map(batch, range(0, len(ids), batch_size)))


def _parse(code, fields, source, now):
    """上游午休和盘后有心跳更新，报价时点最多取该时段的收盘时刻。"""
    if source == "sina":
        name, opening, prev, last, high, low, bid = fields[:7]
        volume, buyers, sellers = fields[8], fields[10], fields[20]
        ts = datetime.fromisoformat(fields[30] + " " + fields[31])
        if fields[32] != "00":
            return None
    else:
        name = fields[1]
        last, prev, opening, volume = fields[3:7]
        high, low = fields[33:35]
        bid, buyers, sellers = fields[9], fields[10], fields[20]
        ts = datetime.strptime(fields[30], "%Y%m%d%H%M%S")
        if fields[2] != code[2:]:
            return None
    if (ts.tzinfo or ts > now + timedelta(seconds=5) or ts.weekday() >= 5 or ts.time() < OPEN
            or not name.strip() or int(volume) <= 0):
        return None
    if LUNCH <= ts.time() < RESUME:
        ts = datetime.combine(ts.date(), LUNCH)
    elif ts.time() >= CLOSE:
        ts = datetime.combine(ts.date(), CLOSE)

    values = tuple(map(float, (opening, prev, last, high, low)))
    opening, prev, last, high, low = values
    if (not all(0 < x < 1_000_000 and isfinite(x) for x in values)
            or not low <= last <= high or not low <= opening <= high):
        return None
    sealed = False
    if code != INDEX:
        if "ST" in name.upper() or "退" in name or any(round(x, 2) != x for x in values):
            return None
        bottom, cap = limits(code[2:], prev, ts.date().isoformat())
        if not bottom <= low <= high <= cap:
            return None
        if source == "qq" and (float(fields[47]), float(fields[48])) != (cap, bottom):
            return None
        sealed = last == cap == float(bid) and int(buyers) > 0 and int(sellers) == 0
    item = dict(code=code[2:], name=name.strip(), last=last, r1=last / prev - 1)
    return ts, item, sealed


def summarize(raw, source, stocks, now):
    """不接收重复代码。个别异常不参与统计，整批缺失或过于离散时换源。"""
    text = raw.decode("gb18030")
    records = {}
    pattern = r'((?:sh|sz)[0-9]{6})="([^"]*)"'
    for code, payload in re.findall(pattern, text):
        if code in records or code != INDEX and code not in stocks:
            raise ValueError("行情代码重复或不属于请求池")
        fields = payload.split("," if source == "sina" else "~")
        try:
            records[code] = _parse(code, fields, source, now)
        except (IndexError, ValueError, OverflowError):
            records[code] = None
    if not records.get(INDEX):
        raise ValueError("沪深 300 报价缺失")
    tick, index, _ = records.pop(INDEX)
    if records.keys() != stocks.keys():
        raise ValueError("行情批次缺失")
    groups, quotes, leaders = defaultdict(list), {}, []
    as_of = tick
    for symbol, record in records.items():
        if not record:
            continue
        ts, row, sealed = record
        if ts.date() != tick.date() or abs(ts - tick) > MAX_DELAY:
            continue
        as_of = min(as_of, ts)
        quotes[row["code"]] = row
        groups[stocks[symbol]].append(row)
        if sealed:
            leaders.append(dict(row, industry=stocks[symbol]))
    count = len(quotes)
    if count < len(stocks) * .9:
        raise ValueError("同时点有效行情覆盖不足")
    up = sum(q["r1"] > 0 for q in quotes.values())
    down = sum(q["r1"] < 0 for q in quotes.values())
    sectors = []
    for name, rows in groups.items():
        if len(rows) < 5:
            continue
        leader = min(rows, key=lambda r: (-r["r1"], r["code"]))
        sectors.append(dict(name=name, count=len(rows), leader=leader["name"],
                            breadth=sum(q["r1"] > 0 for q in rows) / len(rows),
                            r1=sum(q["r1"] for q in rows) / len(rows)))
    sectors.sort(key=lambda r: (-r["r1"], r["name"]))
    leaders.sort(key=lambda r: (-r["r1"], r["code"]))
    return dict(ok=True, source=SOURCES[source][0], as_of=str(as_of), fetched_at=str(now),
                index=index, count=count, universe=len(stocks), up=up, down=down, flat=count - up - down,
                sectors=sectors, leaders=leaders, quotes=quotes)


def session(now):
    if now.weekday() >= 5:
        return "休市"
    if now.time() < OPEN:
        return "盘前"
    if now.time() >= CLOSE:
        return "已收盘"
    if LUNCH <= now.time() < RESUME:
        return "午休"
    return "交易中"


def delayed(view, now):
    stamp = datetime.fromisoformat(view["as_of"])
    if stamp.date() != now.date() or stamp > now + timedelta(seconds=5):
        return True
    if session(now) == "午休":
        return stamp.time() < LUNCH
    if session(now) == "已收盘":
        return stamp.time() < CLOSE
    return now - stamp > MAX_DELAY


def remaining(now, checked, ttl):
    """其他标签页复用缓存时只等待剩余时长，交易时段交界处重新请求。"""
    seconds = ttl - int((now - checked).total_seconds())
    if now.weekday() < 5:
        for boundary in (OPEN, LUNCH, RESUME, CLOSE):
            if now.time() < boundary:
                until = datetime.combine(now.date(), boundary) - now
                seconds = min(seconds, int(until.total_seconds()))
                break
    return max(1, seconds)


class Feed:
    """同一进程仅允许一次在途刷新，缓存只保存完整单源快照。"""
    def __init__(self):
        self.lock = Lock()
        self.data = self.checked = None
        self.ttl = 0
        self.failed = False

    def _refresh(self):
        best = self.data
        self.failed = True
        for source in SOURCES:
            try:
                stocks = directory()
                raw = download(source, stocks)
                now = clock()
                view = summarize(raw, source, stocks, now)
            except (OSError, HTTPException, ValueError, KeyError, csv.Error):
                continue
            if best is None or view["as_of"] >= best["as_of"]:
                best, self.failed = view, False
                if not delayed(view, now):
                    break
        self.data = best
        self.checked = clock()

    def snapshot(self):
        with self.lock:
            now = clock()
            if (not self.checked or session(now) != session(self.checked) or now.date() != self.checked.date()
                    or not 0 <= (now - self.checked).total_seconds() < self.ttl):
                self._refresh()
                now = clock()
            phase = session(now)
            if not self.data:
                self.ttl = 30
                return dict(ok=False, stale=True, session="行情待确认", source="", as_of=None, fetched_at=None,
                            message="行情暂不可用，稍后重试。", index=None,
                            refresh_seconds=remaining(now, self.checked, self.ttl),
                            universe=0, count=0, up=0, flat=0, down=0, sectors=[], leaders=[], quotes={})
            stale = self.failed or delayed(self.data, now)
            if self.failed:
                message = "刷新失败，展示最近一次有效快照。"
            elif stale:
                message = "报价已延迟或非当日数据，请核对行情时间。"
            elif phase == "交易中":
                message = "分批行情可能有延迟，时间取最早有效报价。"
            else:
                message = "展示最近的交易时段行情。"
            self.ttl = 60 if phase == "交易中" or self.failed else 300
            quote = datetime.fromisoformat(self.data["as_of"])
            if phase == "交易中" and not stale:
                expires = (quote + MAX_DELAY - self.checked).total_seconds()
                self.ttl = min(self.ttl, max(1, int(expires)))
            if phase in ("交易中", "午休", "已收盘") and quote.date() != now.date():
                phase = "待确认"
            return dict(self.data, stale=stale, session=phase, message=message,
                        refresh_seconds=remaining(now, self.checked, self.ttl))


_feed = Feed()


def snapshot():
    return _feed.snapshot()
