import datetime
import os
from predictor import Predictor
import akshare as ak
import pandas as pd

__framework_version__ = "v2.1.0 - 2025-09-17"
start_date = "20180101"

def fetch_daily(symbol: str, start_date="20180101", end_date=None, adjust: str = "qfq"):
    """拉取单只 A 股日线"""
    if end_date is None:
        end_date = datetime.datetime.now().strftime("%Y%m%d")

    df = ak.stock_zh_a_hist(
        symbol=symbol,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust=adjust
    )

    df = df.rename(columns={
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume"
    })
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    return df

def log_query(symbol: str, prob: float, start_date, last_date):
    """ 记录查询日志 """
    log_file = os.path.join(os.path.dirname(__file__), "query_log.txt")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.datetime.now().replace(microsecond=0)}] __framework_version__={__framework_version__}, predictor.__kernel_version__={predictor.getVersion()} \n"
                f" {symbol} start_date={start_date}, last_date={last_date}, prob={prob:.4f}\n")

if __name__ == "__main__":
    symbol = input("请输入股票代码（示例：600000 或 000001）：").strip()
    end_date = input("请输入数据截止日期（格式YYYYMMDD，默认今天）：") or None

    # 1. 拉取行情数据
    df_raw = fetch_daily(symbol, start_date=start_date, end_date=end_date, adjust="qfq")
    print(f"原始数据行数: {len(df_raw)}")

    # 2. 初始化 predictor
    predictor = Predictor()

    # 3. 特征工程
    df_featured = predictor.add_features(df_raw)
    print(f"处理后数据行数: {len(df_featured)}")

    # 4. 用历史数据训练
    predictor.fit(df_featured)

    # 5. 预测明日上涨概率
    prob = predictor.predict(df_featured)
    last_date = df_raw['date'].iloc[-1].date()
    print(f"\n基于截止到 {last_date} 的数据，{symbol} 明日上涨概率预测: {prob:.4f}")

    log_query(symbol, prob, start_date, last_date)
