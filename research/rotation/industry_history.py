"""中上协行业大类的历史快照，以实际发布日期对齐冻结池的永久代码。"""

from datetime import date

import numpy as np
import pandas as pd

from study_data import DOCS

HISTORY = DOCS / "v8-industry-history.csv"


def memberships(tape, path=HISTORY):
    """返回按交易日和股票排列的行业名称。无可用分类时返回空字符串。"""
    history = pd.read_csv(path, dtype=str, keep_default_na=False)
    if (list(history) != ["published", "symbol", "code", "industry"]
            or history.empty
            or not history.symbol.str.fullmatch(r"[036][0-9]{5}").all()
            or not history.code.str.fullmatch(r"[0-9]{2}").all()
            or not history.industry.str.strip().ne("").all()
            or history.duplicated(["published", "symbol"]).any()
            or history.groupby(["published", "code"]).industry.nunique().max() != 1):
        raise ValueError("行业分类缺失、重复或同一期大类代码与名称不一致")
    groups = history.pivot(index="published", columns="symbol", values="industry").sort_index()
    if any(date.fromisoformat(day).isoformat() != day for day in groups.index):
        raise ValueError("行业发布日期无效")
    # 全量快照不向前也不跨期填空。发布日期没有时分信息，信号日严格晚于发布日期。
    values = groups.reindex(columns=tape.symbols).to_numpy(dtype=object, na_value="")
    rows = groups.index.searchsorted(list(tape.dates), side="left")
    empty = np.full((1, len(tape.symbols)), "", dtype=object)
    return np.vstack([empty, values])[rows]
