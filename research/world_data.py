"""从公开来源采集冻结区间，保留原始归档供离线核查；不将原始点位上传。"""

from io import StringIO
import json
import re

import pandas as pd
import requests

from .feeds import AS_OF

START, END = "2017-01-01", AS_OF
WB = {"gdp": "NY.GDP.MKTP.KD.ZG", "deflator": "NY.GDP.DEFL.KD.ZG", "cpi": "FP.CPI.TOTL.ZG"}
INDICES = ("SPX", "IXIC", "HSI", "NKY", "KOSPI", "SMI")
US_CUTOFF, EUROPE_CUTOFF = "2026-12-24", "2026-12-23"


def get(url, **params):
    r = requests.get(url, params=params or None, timeout=90)
    r.raise_for_status()
    return r


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    import akshare as ak

    targets = {
        "SPX": (ak.index_us_stock_sina, ".INX"),
        "IXIC": (ak.index_us_stock_sina, ".IXIC"),
        "HSI": (ak.stock_hk_index_daily_sina, "HSI"),
        "NKY": (ak.index_global_hist_sina, "日经225指数"),
        "KOSPI": (ak.index_global_hist_sina, "首尔综合指数"),
        "SMI": (ak.index_global_hist_sina, "瑞士股票指数"),
    }
    for t, (func, symbol) in targets.items():
        d = func(symbol=symbol)[["date", "close"]].copy()
        d.date = pd.to_datetime(d.date)
        d[d.date.between(START, END)].sort_values("date").to_csv(root / f"sina_{t}.csv", index=False)
    for k in ("SP500", "NASDAQCOM", "NIKKEI225"):
        raw = get("https://fred.stlouisfed.org/graph/fredgraph.csv", id=k, cosd=START, coed=END).text
        d = pd.read_csv(StringIO(raw), na_values=["."]).dropna()
        d.columns = ["date", "close"]
        d.to_csv(root / f"fred_{k}.csv", index=False)
    r = get(
        "https://fchart.stock.naver.com/sise.nhn",
        symbol="KOSPI",
        timeframe="day",
        count=3000,
        requestType=0,
    )
    (root / "kr.txt").write_text(r.text, encoding="utf-8")
    snb = get("https://data.snb.ch/api/cube/capchstocki/data/csv/en", fromDate=START)
    (root / "swiss.txt").write_text(snb.content.decode("utf-8-sig"), encoding="utf-8")
    rows = []
    for y in range(2017, 2027, 2):
        start, end = f"{y}-01-01", min(END, f"{y+1}-12-31")
        q = get(
            "https://web.ifzq.gtimg.cn/appstock/app/hkfqkline/get", param=f"hkHSI,day,{start},{end},640,qfq"
        )
        rows.extend((v[0], float(v[2])) for v in q.json()["data"]["hkHSI"]["day"] if start <= v[0] <= end)
    pd.DataFrame(rows, columns=["date", "close"]).to_csv(root / "tx_hsi.csv", index=False)
    wb_url = "https://api.worldbank.org/v2"
    ver = get(f"{wb_url}/sources/57/version", format="json", per_page=500).json()
    ids = [x["id"] for x in ver["source"][0]["concept"][0]["variable"] if "201602" <= x["id"] <= "202611"]
    (root / "wdi_versions.txt").write_text(json.dumps(ver), encoding="utf-8")
    u = f"{wb_url}/sources/57/country/WLD/series/{';'.join(WB.values())}/time/all/version/{';'.join(ids)}/data"
    q = get(u, format="json", per_page=24000).json()
    if q["pages"] != 1:
        raise ValueError("WDI 数据需要分页")
    rows = [
        {**{i["concept"].lower(): i["id"] for i in rec["variable"]}, "value": rec["value"]}
        for rec in q["source"]["data"]
    ]
    pd.DataFrame(rows).to_csv(root / "wb_archive_raw.csv", index=False)


def load(path):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if not (df.index.is_unique and df.index.is_monotonic_increasing and df.close.gt(0).all()):
        raise ValueError(f"日线顺序或点位异常 {path.name}")
    return df.close


def rebuild(root):
    sina = {t: load(root / f"sina_{t}.csv") for t in INDICES}
    tx = load(root / "tx_hsi.csv")
    f = {
        t: load(root / f"fred_{k}.csv")
        for t, k in (("SPX", "SP500"), ("IXIC", "NASDAQCOM"), ("NKY", "NIKKEI225"))
    }
    # Use confirmed U.S. trading days. FRED includes a stray Good Friday print for NASDAQCOM.
    out = {}
    for t in ("SPX", "IXIC"):
        dates = sina[t].loc[START:US_CUTOFF].index
        out[t] = f[t].reindex(dates).combine_first(sina[t].loc[dates])
    out["NKY"] = f["NKY"].loc[START:END]
    hk = sina["HSI"].loc[START:END]
    out["HSI"] = pd.concat([hk, tx[(tx.index > hk.index.max()) & (tx.index <= END)]])
    raw = (root / "kr.txt").read_text(encoding="utf-8")
    rows = [v.split("|") for v in re.findall('<item data="([^"]+)"', raw)]
    out["KOSPI"] = pd.Series(
        [float(r[4]) for r in rows], index=pd.to_datetime([r[0] for r in rows], format="%Y%m%d")
    ).loc[START:END]
    raw = (root / "swiss.txt").read_text(encoding="utf-8")
    df = pd.read_csv(StringIO(raw[raw.index('"Date";"D0";"Value"') :]), sep=";", parse_dates=["Date"])
    snb = df.loc[df.D0.eq("SMISMIDR")].dropna().set_index("Date").Value.loc[START:EUROPE_CUTOFF]
    s = sina["SMI"].loc[START:EUROPE_CUTOFF]
    out["SMI"] = pd.concat([snb, s[s.index > snb.index.max()]])
    return out


def vintage_means(data):
    rows = []
    for version, frame in data.groupby("version"):
        stamp = pd.to_datetime(str(version), format="%Y%m")
        pair = frame.set_index("year")[["gdp", "deflator"]].sort_index().dropna().tail(30)
        if (
            len(pair) != 30
            or not pair.index.to_series().diff().dropna().eq(1).all()
            or pair.index.max() >= stamp.year
        ):
            raise ValueError("历史版本应有完整的 30 年数据，且不含当年预测")
        record = dict(
            version=str(version),
            available_from=stamp + pd.offsets.MonthBegin(1),
            latest_year=int(pair.index[-1]),
            first_year=int(pair.index[0]),
        )
        for col in pair:
            for n in [5, 10, 20, 30]:
                record[f"{col}_ma{n}"] = pair[col].tail(n).mean()
            record[f"{col}_10m30"] = record[f"{col}_ma10"] - record[f"{col}_ma30"]
        rows.append(record)
    return pd.DataFrame(rows)


def archive(root):
    raw = pd.read_csv(root / "wb_archive_raw.csv", dtype={"version": str})
    if not raw.country.eq("WLD").all():
        raise ValueError("需要全球口径")
    raw["year"] = raw.time.str[2:].astype(int)
    raw["series"] = raw.series.map({v: k for k, v in WB.items()})
    annual = raw.pivot(index=["version", "year"], columns="series", values="value").reset_index()
    return vintage_means(annual)


def world(root, online=False):
    if online:
        fetch(root)
    series = rebuild(root)
    for key, price in series.items():
        days = price.loc["2018":]
        if (
            not days.gt(0).all()
            or not price.index.is_unique
            or not price.index.is_monotonic_increasing
            or days.index[0] >= pd.Timestamp("2018-01-09")
            or days.index[-1] < pd.Timestamp(EUROPE_CUTOFF)
            or (days.index.day_of_week >= 5).any()
            or price.pct_change(fill_method=None).abs().max() >= 0.35
        ):
            raise ValueError(f"{key} 历史行情覆盖或收益异常")
    if not series["IXIC"].index.equals(series["SPX"].index):
        raise ValueError("美股交易日期不一致")
    return series, archive(root)
