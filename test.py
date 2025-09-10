# screener_v0.py
import datetime as dt
from pathlib import Path
import pandas as pd
import numpy as np
import akshare as ak

# =========== 配置 ===========
USE_PREFIX = ("60", "00")    # 只看 60/00 开头
ADJUST = "qfq"               # qfq: 前复权, hfq: 后复权, None: 不复权
LOOKBACK_CAL_DAYS = 420      # 为了拿够60日均线，取足历法天数
VOLUME_BOOST = 1.5           # 成交额放量阈值
MAX_STOCKS = None            # 调试时可设为 200 限制数量，加快首次跑数
OUT_DIR = Path("./output")
OUT_DIR.mkdir(exist_ok=True, parents=True)

def get_universe():
    """全 A 代码+简称，过滤 60/00 开头"""
    df = ak.stock_info_a_code_name()  # code, name
    df = df[df["code"].astype(str).str.startswith(USE_PREFIX)]
    # 过滤 ST
    df = df[~df["name"].str.contains("ST", case=False, na=False)]
    if MAX_STOCKS:
        df = df.head(MAX_STOCKS)
    return df.reset_index(drop=True)

def get_hist_df(code: str) -> pd.DataFrame:
    """取单只股票日线历史（含成交量/成交额），用于技术指标"""
    start = (dt.date.today() - dt.timedelta(days=LOOKBACK_CAL_DAYS)).strftime("%Y%m%d")
    df = ak.stock_zh_a_hist(
        symbol=code,
        period="daily",
        start_date=start,
        end_date=None,
        adjust=ADJUST
    )
    # 统一列名（AKShare 已是中文列：日期/开盘/收盘/最高/最低/成交量/成交额）
    df = df[["日期", "开盘", "收盘", "最高", "最低", "成交量", "成交额"]].copy()
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期").reset_index(drop=True)

    # 技术指标
    df["ma20"] = df["收盘"].rolling(20).mean()
    df["ma60"] = df["收盘"].rolling(60).mean()
    df["amt20"] = df["成交额"].rolling(20).mean()

    return df

def pass_strategy(df: pd.DataFrame) -> bool:
    """简单策略规则判断：均线多头 + 20MA向上 + 成交额放量"""
    if len(df) < 60:
        return False
    last = df.iloc[-1]
    prev = df.iloc[-2]

    cond_ma = (last["收盘"] > last["ma20"] > last["ma60"])
    cond_slope = (last["ma20"] > prev["ma20"])
    cond_amt = (last["成交额"] > VOLUME_BOOST * last["amt20"])

    return bool(cond_ma and cond_slope and cond_amt)

def run_screen():
    pool = get_universe()
    results = []

    # 名称映射便于输出
    code2name = dict(zip(pool["code"], pool["name"]))

    for i, code in enumerate(pool["code"], 1):
        try:
            df = get_hist_df(code)
            if pass_strategy(df):
                last = df.iloc[-1]
                results.append({
                    "代码": code,
                    "名称": code2name.get(code, ""),
                    "交易日": last["日期"].date().isoformat(),
                    "收盘": last["收盘"],
                    "MA20": last["ma20"],
                    "MA60": last["ma60"],
                    "当日成交额": last["成交额"],
                    "近20日均成交额": last["amt20"],
                })
        except Exception as e:
            # 网络抖动或个别退市/停牌数据异常时跳过
            print(f"[WARN] {code} 异常：{e}")

        if i % 100 == 0:
            print(f"...已处理 {i} / {len(pool)}")

    res_df = pd.DataFrame(results).sort_values(["交易日", "代码"]).reset_index(drop=True)
    ts = dt.datetime.now().strftime("%Y%m%d")
    out_file = OUT_DIR / f"screener_{ts}.csv"
    res_df.to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"\n✅ 本次命中 {len(res_df)} 只股票，已保存：{out_file}")
    if not res_df.empty:
        print(res_df.head(20).to_string(index=False))

if __name__ == "__main__":
    run_screen()
