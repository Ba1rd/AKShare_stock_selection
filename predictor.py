import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

__kernel_version__ = "v1.0 - 2025-09-17"

class Predictor:
    def __init__(self):
        # 初始化模型和 scaler
        self.model = XGBClassifier(
            n_estimators=200,
            eval_metric='logloss',
            random_state=42
        )
        self.scaler = StandardScaler()
        self.feature_cols = None

    def add_features(self, df: pd.DataFrame, ma_windows=[5, 10, 20], ret_lags=[1, 2, 3]) -> pd.DataFrame:
        """构造特征"""
        df = df.copy()
        df['close'] = df['close'].astype(float)

        # 今日收益率
        df['ret_1d'] = df['close'].pct_change(1)

        # 滞后收益率
        for lag in ret_lags:
            df[f'ret_lag_{lag}'] = df['ret_1d'].shift(lag)

        # 移动均线 & 偏离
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

        # MACD
        exp12 = df['close'].ewm(span=12, adjust=False).mean()
        exp26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp12 - exp26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()

        # RSI
        delta = df['close'].diff()
        gain = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(com=13, adjust=False).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))

        # 标签：明日是否上涨
        df['close_next'] = df['close'].shift(-1)
        df['target_up_next'] = (df['close_next'] > df['close']).astype(int)

        # 丢掉空值
        df = df.dropna().reset_index(drop=True)
        return df

    def prepare_X_y(self, df: pd.DataFrame):
        """准备特征矩阵和标签"""
        exclude = {'date', 'target_up_next', 'close_next'}
        feature_cols = [c for c in df.columns if df[c].dtype in [np.float64, np.int64] and c not in exclude]
        self.feature_cols = feature_cols
        X = df[feature_cols].values
        y = df['target_up_next'].values
        return X, y

    def fit(self, df_featured: pd.DataFrame):
        """用已处理好的数据训练模型"""
        X, y = self.prepare_X_y(df_featured)
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s, y)

    def predict(self, df_featured: pd.DataFrame) -> float:
        """用已处理好的数据预测明日上涨概率"""
        X, _ = self.prepare_X_y(df_featured)
        X_last = X[[-1]]
        X_last_s = self.scaler.transform(X_last)
        prob = self.model.predict_proba(X_last_s)[:, 1][0]
        return prob
    
    def getVersion(self):
        return __kernel_version__
