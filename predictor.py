import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

__kernel_version__ = "v2.1 - 2025-10-20"

class Predictor:
    def __init__(self):
        # 初始化 scaler
        self.model = None
        self.scaler = StandardScaler()
        self.feature_cols = None

    def add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """构造特征 (v2.1 精简版)"""
        df = df.copy()
        df['close'] = df['close'].astype(float)
        df['high'] = df['high'].astype(float)
        df['low'] = df['low'].astype(float)

        # 收益率
        df['ret_1d'] = df['close'].pct_change(1)
        df['ret_lag_1'] = df['ret_1d'].shift(1)

        # 移动均线 (5日, 20日)
        df['ma_5'] = df['close'].rolling(5).mean()
        df['close_ma_diff_5'] = (df['close'] - df['ma_5']) / df['ma_5']
        df['ma_20'] = df['close'].rolling(20).mean()
        df['close_ma_diff_20'] = (df['close'] - df['ma_20']) / df['ma_20']

        # 成交量相关
        if 'volume' in df.columns:
            df['vol'] = df['volume'].astype(float)
            df['vol_change_1d'] = df['vol'].pct_change(1)
            df['vol_ma_5'] = df['vol'].rolling(5).mean()
            df['vol_ma_ratio'] = df['vol'] / df['vol_ma_5']

        # 波动率 (20日)
        df['volatility_20'] = df['ret_1d'].rolling(20).std()

        # RSI
        delta = df['close'].diff()
        gain = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(com=13, adjust=False).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))

        # Bollinger Bands
        ma_20 = df['close'].rolling(20).mean()
        std_20 = df['close'].rolling(20).std()
        df['b_upper'] = ma_20 + (2 * std_20)
        df['b_lower'] = ma_20 - (2 * std_20)
        df['b_width'] = (df['b_upper'] - df['b_lower']) / ma_20
        df['b_percent'] = (df['close'] - df['b_lower']) / (df['b_upper'] - df['b_lower'])

        # 标签：明日是否上涨
        df['close_next'] = df['close'].shift(-1)
        df['target_up_next'] = (df['close_next'] > df['close']).astype(int)

        # 丢掉空值
        df = df.dropna().reset_index(drop=True)
        return df

    def prepare_X_y(self, df: pd.DataFrame):
        """准备特征矩阵和标签"""
        # 显式定义所有要使用的特征列，避免特征泄漏
        self.feature_cols = [
            'ret_1d', 'ret_lag_1',
            'ma_5', 'close_ma_diff_5',
            'ma_20', 'close_ma_diff_20',
            'vol_change_1d', 'vol_ma_5', 'vol_ma_ratio',
            'volatility_20',
            'rsi',
            'b_width', 'b_percent'
        ]
        
        # 确保所有定义的特征都存在于DataFrame中
        existing_features = [f for f in self.feature_cols if f in df.columns]
        
        X = df[existing_features].values
        y = df['target_up_next'].values
        return X, y

    def fit(self, df_featured: pd.DataFrame):
        """用已处理好的数据训练模型"""
        X, y = self.prepare_X_y(df_featured)

        # 计算样本权重以处理不平衡问题
        if np.count_nonzero(y == 1) > 0:
            scale_pos_weight = np.count_nonzero(y == 0) / np.count_nonzero(y == 1)
        else:
            scale_pos_weight = 1

        # 在fit中初始化模型
        self.model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,  # 降低深度
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss',
            random_state=42,
            scale_pos_weight=scale_pos_weight
        )

        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s, y)

    def predict(self, df_featured: pd.DataFrame) -> float:
        """用已处理好的数据预测明日上涨概率"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit() 方法。")
        
        X, _ = self.prepare_X_y(df_featured)
        X_last = X[[-1]]
        X_last_s = self.scaler.transform(X_last)
        prob = self.model.predict_proba(X_last_s)[:, 1][0]
        return prob
    
    def getVersion(self):
        return __kernel_version__
