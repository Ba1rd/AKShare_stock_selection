"""
akshare_nextday_prob.py
示例：用 AkShare 拉取日线，构造简单特征，训练二分类模型，输出明日（next day）上涨概率。

注意：
- 需要 Python 3.8+，安装依赖：akshare, pandas, numpy, scikit-learn, xgboost
    pip install akshare pandas numpy scikit-learn xgboost

- 数据源改为 东方财富 (stock_zh_a_hist)，避免新浪接口的 SSL 问题
"""

import akshare as ak
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import datetime
import warnings
import os

warnings.filterwarnings("ignore")

# 版本号
VERSION = "v1.2.0"
start_date = "20250101"


def fetch_daily(symbol: str, start_date=start_date, end_date=None, adjust: str = "qfq"):
    """
    拉取单只 A 股日线（复权）
    symbol 示例: 'sh600000' 或 'sz000001'
    start_date/end_date: 格式 'YYYYMMDD' 或 None
    adjust: 'qfq' 或 'hfq' 或 ''(不复权)
    """
    if end_date is None:
        end_date = datetime.datetime.now().strftime("%Y%m%d")

    print("===== fetch_daily =====")
    print("start_date", start_date)
    print("end_date", end_date)
    print("===== end =====")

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
    print("数据日期范围:", df['date'].min().date(), "至", df['date'].max().date())
    return df


def add_features(df: pd.DataFrame, ma_windows=[5, 10, 20], ret_lags=[1, 2, 3]):
    """
    构造特征：
    - 当日收益率、滞后收益率
    - 多个移动平均线与价格之差比
    - 成交量变化率
    - 波动率（过去 N 日）
    """
    df = df.copy()
    df['close'] = df['close'].astype(float)

    # 今日收益率（相对于前收盘）
    df['ret_1d'] = df['close'].pct_change(1)

    # 滞后收益率特征
    for lag in ret_lags:
        df[f'ret_lag_{lag}'] = df['ret_1d'].shift(lag)

    # 移动均线 & 与收盘价的偏离
    for w in ma_windows:
        df[f'ma_{w}'] = df['close'].rolling(w).mean()
        df[f'close_ma_diff_{w}'] = (df['close'] - df[f'ma_{w}']) / df[f'ma_{w}']

    # 成交量相关
    if 'volume' in df.columns:
        df['vol'] = df['volume'].astype(float)
        df['vol_change_1d'] = df['vol'].pct_change(1)
        df['vol_ma_5'] = df['vol'].rolling(5).mean()
        df['vol_ma_ratio'] = df['vol'] / df['vol_ma_5']

    # 波动率
    df['volatility_5'] = df['ret_1d'].rolling(5).std()
    df['volatility_20'] = df['ret_1d'].rolling(20).std()

    # label: next day up (1) or not (0)
    df['close_next'] = df['close'].shift(-1)
    df['target_up_next'] = (df['close_next'] > df['close']).astype(int)

    # drop rows with NaN in features/targets
    df = df.dropna().reset_index(drop=True)
    return df


def prepare_X_y(df: pd.DataFrame, feature_cols=None):
    if feature_cols is None:
        # 自动挑选数值型特征（排除日期、target等）
        exclude = {'date', 'target_up_next', 'close_next'}
        feature_cols = [c for c in df.columns if df[c].dtype in [np.float64, np.int64] and c not in exclude]
    X = df[feature_cols].values
    y = df['target_up_next'].values
    return X, y, feature_cols


def train_time_series_model(X, y, dates, model=None, n_splits=3):
    """
    使用时间序列交叉验证（TimeSeriesSplit）训练并返回训练好的模型（用最后一折训练全量）
    以及验证分数
    """
    if model is None:
        model = XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=42)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    aucs = []
    accs = []
    fold = 0
    for train_idx, test_idx in tscv.split(X):
        fold += 1
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # 标准化
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        m = XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric='logloss', random_state=42)
        m.fit(X_train_s, y_train)
        proba = m.predict_proba(X_test_s)[:, 1]
        y_pred = (proba >= 0.5).astype(int)

        auc = roc_auc_score(y_test, proba)
        acc = accuracy_score(y_test, y_pred)
        aucs.append(auc)
        accs.append(acc)
        print(f"Fold {fold} - AUC: {auc:.4f}, Acc: {acc:.4f}")

    # 最后在全部样本上训练最终模型（用最后一次 scaler）
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    model.fit(X_s, y)
    return model, scaler, {'fold_aucs': aucs, 'fold_accs': accs}


def predict_next_day_prob(df, model, scaler, feature_cols):
    """
    对最近一条数据预测明日上涨概率
    """
    X_last = df[feature_cols].iloc[[-1]].values
    X_last_s = scaler.transform(X_last)
    prob = model.predict_proba(X_last_s)[:, 1][0]
    return prob


def log_query(symbol: str, prob: float, start_date, last_date, raw_rows: int, processed_rows: int):
    """
    记录查询日志
    """
    log_file = os.path.join(os.path.dirname(__file__), "query_log.txt")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.datetime.now().replace(microsecond=0)}] {symbol}, rows_raw={raw_rows}, rows_proc={processed_rows}, \n"
                f"            start_date={start_date}, last_date={last_date}, prob={prob:.4f}, version={VERSION}\n")


if __name__ == "__main__":
    print(f"===  {VERSION} ===")

    # ========== 配置 ==========
    symbol = input("请输入股票代码（示例：600000 或 000001）：").strip()
    end_date = input("请输入数据截止日期（格式YYYYMMDD，默认今天）：") or None

    # ========== 拉取数据 ==========
    print("fetching data for", symbol)
    df_raw = fetch_daily(symbol, start_date=start_date, end_date=end_date, adjust="qfq")
    print("raw rows:", len(df_raw))

    # ========== 特征工程 ==========
    df = add_features(df_raw)
    print("rows after feature engineering:", len(df))

    # ========== 划分 X, y ==========
    X, y, feature_cols = prepare_X_y(df)
    # print("features:", feature_cols)

    # ========== 训练模型（时间序列 CV）==========
    model, scaler, scores = train_time_series_model(X, y, dates=df['date'].values, n_splits=3)
    # print("CV AUCs:", scores['fold_aucs'])
    # print("CV Accs:", scores['fold_accs'])

    # ========== 预测最近一天的涨概率 ==========
    prob = predict_next_day_prob(df, model, scaler, feature_cols)
    last_date = df['date'].iloc[-1].date()
    print(f"基于截止到 {last_date} 的数据，{symbol} 明日上涨概率预测: {prob:.4f}")

    # ========== 写日志 ==========
    log_query(symbol, prob, start_date, last_date, len(df_raw), len(df))

