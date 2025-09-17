import akshare as ak
import pandas as pd
import numpy as np

# 设置 pandas 显示选项，避免省略号
pd.set_option("display.max_rows", None)      # 显示所有行
pd.set_option("display.max_columns", None)   # 显示所有列
pd.set_option("display.width", None)         # 不折行显示
pd.set_option("display.max_colwidth", None)  # 列内容完整显示

df = ak.stock_zh_a_hist(
    symbol="600000",
    period="daily",
    start_date="20250901",
    end_date="20250915",
    adjust="qfq"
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

print(df)

df['close'] = df['close'].astype(float)

print(df)
