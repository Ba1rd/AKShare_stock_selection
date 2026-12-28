"""收盘后用最新交易日的技术指标估计下一交易日的上涨分数。"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from signals import ETFS, enrich

__kernel_version__ = "v4.0.0"
DEFAULT_MODEL = "legacy"
SHRINK = .35
MIN_TRAIN_ROWS = 20

PRICE_FEATURES = (
    "ret_1d", "ret_lag_1", "ma_5", "close_ma_diff_5", "ma_20",
    "close_ma_diff_20", "volatility_20", "rsi", "b_width", "b_percent",
)
VOLUME_FEATURES = ("vol_change_1d", "vol_ma_5", "vol_ma_ratio")

# 每行仅新增一个因子组。v3.1 的特征和次序保留作对照。
RELATIVE_PRICE = ("ret_1d", "ret_lag_1", "ret_5d", "ret_20d", "close_ma_diff_5",
                  "close_ma_diff_20", "volatility_20", "rsi")
RELATIVE_VOLUME = ("vol_ratio20", "vol_trend", "signed_volume")
MARKET = ("mkt_ret1", "mkt_ret20", "regime", "relative20")
FUNDS = tuple(f"etf_{code}" for code in ETFS) + ("style_spread",)
CANDIDATES = {
    "price": RELATIVE_PRICE,
    "volume": RELATIVE_PRICE + RELATIVE_VOLUME,
    "market": RELATIVE_PRICE + RELATIVE_VOLUME + MARKET,
    "full": RELATIVE_PRICE + RELATIVE_VOLUME + MARKET + FUNDS,
}

MODEL_NAMES = {
    "legacy": "原模型 v3.1",
    "price": "相对价格",
    "volume": "价格与量能",
    "market": "量价与大盘",
    "full": "全因子含 ETF",
}
MODEL_NAMES.update({k + "@35": MODEL_NAMES[k] + " · 收缩" for k in CANDIDATES})


def trade_dates(dates: pd.Series) -> pd.Series:
    """拒绝乱序和重复日线，避免数字日期被误读为 Unix 纳秒。"""
    if pd.api.types.is_numeric_dtype(dates):
        dates = pd.to_datetime(dates.astype(str), format="%Y%m%d")
    else:
        dates = pd.to_datetime(dates)
    dates = dates.dt.normalize()
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("交易日必须有效、唯一且按日期升序排列。")
    return dates


def _matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = [name for name in columns if name not in frame]
    if missing:
        raise ValueError(f"缺少模型特征 {', '.join(missing)}")
    values = frame[columns].astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("模型特征包含空值或无穷值，请检查行情。")
    return values


class Predictor:
    def __init__(self, profile="legacy", weight=1.0):
        if not isinstance(profile, str) or profile not in ("legacy", *CANDIDATES):
            raise ValueError("未知的因子组合")
        if type(weight) not in (int, float) or not 0 < weight <= 1:
            raise ValueError("模型权重应大于 0 且不超过 1")
        self.profile = profile
        self.weight = weight
        self.model = None
        self.feature_cols = []
        self.samples = 0
        self.prior = None

    @classmethod
    def from_name(cls, name):
        if not isinstance(name, str) or name not in MODEL_NAMES:
            raise ValueError("未知的因子组合")
        return cls(name.split("@")[0], SHRINK if name.endswith("@35") else 1.0)

    @classmethod
    def for_frame(cls, frame):
        return cls(frame.attrs.get("profile", "legacy"), frame.attrs.get("weight", 1.0))

    def add_features(self, df: pd.DataFrame, context=None) -> pd.DataFrame:
        """行情按交易日升序排列。前 20 行用于预热，最后一行保留未知标签。"""
        if "close" not in df:
            raise ValueError("行情缺少收盘价 close。")
        df = df.copy()
        if "date" in df:
            df["date"] = trade_dates(df["date"])
        close = df["close"] = df["close"].astype(float)
        if not np.isfinite(close).all() or (close <= 0).any():
            raise ValueError("收盘价必须为有限正数。")

        df["ret_1d"] = close.pct_change(fill_method=None)
        df["ret_lag_1"] = df["ret_1d"].shift(1)
        for days in (5, 20):
            ma = close.rolling(days).mean()
            df[f"ma_{days}"] = ma
            df[f"close_ma_diff_{days}"] = close / ma - 1
        df["volatility_20"] = df["ret_1d"].rolling(20).std()

        if "volume" in df:
            volume = df["volume"] = df["volume"].astype(float)
            if not np.isfinite(volume).all() or (volume < 0).any():
                raise ValueError("成交量必须为有限非负数。")
            # 没有可比较的成交量时，让变化率和量比取零。
            previous = volume.shift(1)
            avg = volume.rolling(5).mean()
            df["vol_change_1d"] = (volume / previous.mask(previous == 0) - 1).fillna(0)
            df["vol_ma_5"] = avg
            df["vol_ma_ratio"] = (volume / avg.mask(avg == 0)).fillna(0)

        delta = close.diff()
        gain = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(com=13, adjust=False).mean()
        total = gain + loss
        df["rsi"] = (100 * gain / total.mask(total == 0)).fillna(50)

        width = 4 * close.rolling(20).std()
        df["b_width"] = width / df["ma_20"]
        df["b_percent"] = (0.5 + (close - df["ma_20"]) / width.mask(width == 0)).fillna(0.5)

        # 只有标签引用下一行，不能把未知结果当成未上涨。
        following = close.shift(-1)
        df["target_up_next"] = (following > close).astype(float).where(following.notna())
        df = enrich(df, context)
        df.attrs.update(profile=self.profile, weight=self.weight)
        return df.iloc[20:].reset_index(drop=True)

    def columns(self, frame):
        if self.profile != "legacy":
            return list(CANDIDATES[self.profile])
        columns = list(PRICE_FEATURES)
        if "volume" in frame or any(col in frame for col in VOLUME_FEATURES):
            columns.extend(VOLUME_FEATURES)
        return columns

    def usable(self, frame):
        """先构造下一交易日标签，再剔除所选因子缺失的特征日。"""
        labeled = frame["target_up_next"].notna()
        if self.profile == "legacy":
            return labeled
        columns = self.columns(frame)
        missing = [col for col in columns if col not in frame]
        if missing:
            raise ValueError(f"缺少模型特征 {', '.join(missing)}")
        return labeled & frame[columns].notna().all(axis=1)

    def fit(self, df_featured: pd.DataFrame):
        """只用截至当前已知的二分类标签训练，保留本次训练的列名和顺序。"""
        self.model = None
        self.feature_cols = []
        self.samples = 0
        self.prior = None
        known = df_featured[self.usable(df_featured)]
        if len(known) < MIN_TRAIN_ROWS:
            raise ValueError(f"样本不足，至少需要 {MIN_TRAIN_ROWS} 个已知涨跌结果。")
        labels = known["target_up_next"]
        if set(labels) != {0, 1}:
            raise ValueError("训练标签必须同时包含上涨和未上涨两类。")

        columns = self.columns(known)
        x = _matrix(known, columns)
        model = XGBClassifier(
            n_estimators=40, max_depth=2, learning_rate=0.05,
            # 长历史要求每个叶子有足够的样本，短历史降低门槛以允许分裂。
            min_child_weight=max(1, min(20, len(known) // 20)), reg_lambda=10,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            random_state=42, n_jobs=1,
        )
        model.fit(x, labels.astype(int))
        self.model = model
        self.feature_cols = columns
        self.prior = float(labels.mean())
        self.samples = len(known)

    def predict(self, df_featured: pd.DataFrame) -> float:
        """只读取最后一行特征，返回未校准的次日上涨分数。"""
        if self.model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit()。")
        if df_featured.empty:
            raise ValueError("缺少最新交易日的特征。")
        latest = _matrix(df_featured.iloc[-1:], self.feature_cols)
        raw = float(self.model.predict_proba(latest)[0, 1])
        return self.weight * raw + (1 - self.weight) * self.prior

    def getVersion(self):
        return __kernel_version__
