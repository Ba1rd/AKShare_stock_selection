"""全市场成交额与收盘梯队。可在已有网页归档上完全离线重放。"""

from datetime import date
import json
import time

from bs4 import BeautifulSoup
import pandas as pd
import requests

from .feeds import AS_OF, BEGIN, checked, write_table

TECH = ("515000", "512480", "588000")


def parse_month(html, month):
    table = BeautifulSoup(html, "html.parser").find("table")
    headers = [x.get_text(strip=True) for x in table.find_all("th")] if table else []
    if headers[:5] != ["交易日", "涨停", "连板", "最高板", "封板率"]:
        raise ValueError("连板月表结构变化")
    rows = {}
    for row in table.select("tbody tr"):
        day, up, lb, height, seal = [x.get_text(strip=True) for x in row.select("td")][:5]
        if day[:7] != month or day in rows:
            raise ValueError("月份错位或重复")
        if BEGIN <= day <= AS_OF:
            rows[day] = int(up), int(lb), int(height.removesuffix("板")), (100-float(seal.removesuffix("%"))) / 100
    if not rows:
        raise ValueError("空月表")
    return rows


def daily_market(line, archive, amount):
    day, _, _, up, _, broken, lb, top, ladder = line[:9]
    heights = {}
    for name, height in ladder or []:
        heights.setdefault(name.strip(), set()).add(height)
    leaders = None
    if top is not None and all(len(v) == 1 for v in heights.values()):
        values = {k: next(iter(v)) for k, v in heights.items()}
        if (not values and top < 3) or (values and min(values.values()) >= 3 and max(values.values()) == top):
            leaders = values

    # 在月表覆盖总量前保留梯队来源的冲突标记。未上报连板总数不等同于零。
    top_mismatch = leaders is not None and day in archive and top != archive[day][2]
    count_mismatch = leaders is not None and lb is not None and lb < len(leaders)
    if day in archive:
        up, lb, top, rate = archive[day]
        source = "lbw"
    else:
        rate = broken / (up + broken)
        source = "scj"
    if not (0 <= lb <= up and top >= 0 and 0 <= rate <= 1 and amount > 0):
        raise ValueError(f"收盘广度异常 {day}")
    return dict(date=day, limit_up=up, lianban=lb, max_board=top, broken_rate=rate,
                amount=amount, high=leaders, source=source,
                top_mismatch=top_mismatch, count_mismatch=count_mismatch)


def cached(path, url, online):
    if not path.exists():
        if not online:
            raise FileNotFoundError(f"缺少缓存 {path}，首次抓取请加 --online")
        response = requests.get(url, timeout=25)
        response.raise_for_status()
        data = response.content.decode("utf-8-sig")
        if path.suffix == ".html":
            parse_month(data, path.stem[4:])
        elif not json.loads(data).get("daily"):
            raise ValueError("台账为空")
        path.write_bytes(response.content)
        time.sleep(3.5)
    return path.read_text(encoding="utf-8-sig")


def tech_prices(folder, online):
    import market

    frames = {}
    for symbol in TECH:
        path = folder / f"{symbol}.csv"
        if not path.exists() and online:
            data = market._download(symbol, date(2018, 1, 1), date.fromisoformat(AS_OF), "hfq", "sh",
                                    market.ak.fund_etf_hist_em, {"period": "daily"})
            write_table(path, data, data.attrs["source"])
        frames[symbol] = checked(path).set_index("date").close
    return pd.DataFrame(frames).sort_index()


def capture_breadth(cache, dates, online=False):
    cache.mkdir(exist_ok=True, parents=True)
    turnover = []
    for symbol in ("sh000001", "sz399106", "bj899050"):
        path = cache / (symbol + "_tx.csv")
        if not path.exists() and online:
            import akshare as ak
            data = ak.stock_zh_index_daily_tx(symbol=symbol, start_date=BEGIN.replace("-", ""),
                                              end_date=AS_OF.replace("-", ""))
            data.to_csv(path, index=False)
        series = pd.read_csv(path, index_col="date", parse_dates=["date"]).amount
        turnover.append(series.reindex(dates))
    amount = sum(turnover) / 1e8
    monthly = {}
    for month in dates.to_period("M").unique().astype(str):
        html = cached(cache / f"lbw_{month}.html", f"https://lianbanwang.com/days/m/{month}.html", online)
        monthly.update(parse_month(html, month))

    rows = []
    for year in dates.year.unique():
        text = cached(cache / f"scj_{year}.json", f"https://www.sancaiju.cn/api/emotion_year.php?y={year}", online)
        for line in json.loads(text)["daily"]:
            if line[0] in amount.index:
                rows.append(daily_market(line, monthly, amount.loc[line[0]]))
    result = pd.DataFrame(rows)
    result.date = pd.to_datetime(result.date)
    result = result.set_index("date").sort_index()
    if not result.index.equals(dates):
        raise ValueError("广度与交易日不一致")
    return result
