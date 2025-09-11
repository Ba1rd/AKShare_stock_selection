"""
akshare_nextday_prob.py
示例：用 AkShare 拉取日线，构造简单特征，训练二分类模型，输出明日（next day）上涨概率。

注意：
- 需要 Python 3.8+，安装依赖：akshare, pandas, numpy, scikit-learn, xgboost（可选）
    pip install akshare pandas numpy scikit-learn xgboost

- AkShare 接口示例文档：stock_zh_a_daily.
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
warnings.filterwarnings("ignore")


def fetch_daily(symbol: str, start_date: str = "20190101", end_date = None, adjust: str = "qfq"):
    """
    拉取单只 A 股日线（复权）
    symbol 示例: 'sh600000' 或 'sz000001'
    start_date/end_date: 格式 'YYYYMMDD' 或 None
    adjust: 'qfq' 或 'hfq' 或 ''(不复权)
    """
    if end_date is None:
        end_date = datetime.datetime.now().strftime("%Y%m%d")
    df = ak.stock_zh_a_daily(symbol=symbol, start_date=start_date, end_date=end_date, adjust="qfq")
    # akshare 返回的列通常包含 date, open, high, low, close, volume, ...
    df = df.rename(columns={df.columns[0]: "date"}).copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    return df


def add_features(df: pd.DataFrame, ma_windows=[5, 10, 20], ret_lags=[1,2,3]):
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
    # 成交量相关（注意 akshare volume 单位可能不同）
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
        exclude = {'date','target_up_next','close_next'}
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
        proba = m.predict_proba(X_test_s)[:,1]
        y_pred = (proba >= 0.5).astype(int)
        auc = roc_auc_score(y_test, proba)
        acc = accuracy_score(y_test, y_pred)
        aucs.append(auc); accs.append(acc)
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
    prob = model.predict_proba(X_last_s)[:,1][0]
    return prob


if __name__ == "__main__":
    # ========== 配置 ==========
    symbol = input("请输入股票代码（示例：浦发银行 sh600000）：")   # 示例：浦发银行 sh600000，改成你要的代码（sh/sz前缀）
    start_date = "20170101"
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
    print("features:", feature_cols)

    # ========== 训练模型（时间序列 CV）==========
    model, scaler, scores = train_time_series_model(X, y, dates=df['date'].values, n_splits=3)
    print("CV AUCs:", scores['fold_aucs'])
    print("CV Accs:", scores['fold_accs'])

    # ========== 预测最近一天的涨概率 ==========
    prob = predict_next_day_prob(df, model, scaler, feature_cols)
    last_date = df['date'].iloc[-1].date()
    print(f"基于截止到 {last_date} 的数据，{symbol} 明日上涨概率预测: {prob:.4f}")

    # ========== 返回更多信息（示例）=========
    # 若要批量股票预测，可把上面过程放到函数，并对每只票循环调用。