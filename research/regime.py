"""收盘时可见的环境与独立的事后检验。只有 macro 参与仓位比较。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .breadth import capture_breadth, tech_prices
from .feeds import BEGIN, MEMBERS, DEFAULT_DIR, checked, read_universe, write_table
from study_data import INDEX, write_json

RULES = {"base": (1., 1., 1.), "moderate": (1., .65, .25), "cautious": (1., .5, 0.)}


def risk(state, rule):
    if rule not in RULES:
        raise ValueError("未知仓位规则")
    return RULES[rule][{"偏牛": 0, "震荡": 1, "偏熊": 2, "未知": 1}[state]]


def macro(price, width):
    df = pd.DataFrame({"index_close": price, "width": width.reindex(price.index)})
    for n in [20, 60, 120]:
        df[f"ma{n}"] = price.rolling(n).mean()
    df["ret60"] = price.pct_change(60, fill_method=None)
    valid = df.notna().all(axis=1) & df.width.between(0, 1)
    votes = pd.concat([np.sign(price - df.ma120), np.sign(df.ma20 - df.ma60),
                       np.sign(df.ret60), (df.width > .55).astype(int) - (df.width < .45).astype(int)], axis=1)
    df["bull"] = (votes > 0).sum(axis=1).where(valid)
    df["bear"] = (votes < 0).sum(axis=1).where(valid)
    df["state"] = np.select([~valid, df.bull >= 3, df.bear >= 3], ["未知", "偏牛", "偏熊"], default="震荡")
    return df


def stock_width(out, dates):
    columns = {}
    for symbol in read_universe().symbol:
        p = checked(out / "prices" / f"{symbol}.csv").set_index("date").close
        mid = p.rolling(60).mean()
        columns[symbol] = (p > mid).astype(float).where(mid.notna()).reindex(dates)
    frame = pd.DataFrame(columns, index=dates)
    n = frame.count(axis=1)
    return frame.mean(axis=1).where(n >= 160), n


def rotation(price, width, tech, breadth):
    df = macro(price, width).join(breadth.drop(columns="high"))
    df["amount_ratio"] = df.amount / df.amount.shift().rolling(20).mean()
    df["amount_5_60"] = df.amount.rolling(5).mean() / df.amount.shift(5).rolling(60).mean()
    for field, name in [("amount_ratio", "liquidity"), ("amount_5_60", "persistent")]:
        x = df[field]
        df[name] = np.select([x.isna(), x <= .85, x >= 1.15], ["未知", "缩量", "放量"], default="正常")
    df["concentration"] = df.lianban / df.limit_up.replace(0, np.nan)
    board_known = df[["limit_up", "lianban", "max_board", "broken_rate"]].notna().all(axis=1)
    active = (df.lianban >= 10) & (df.max_board >= 4) & (df.broken_rate <= .30)
    crowded = (df.max_board >= 4) & (df.concentration >= .20)
    df["board"] = np.select([~board_known, active, crowded], ["未知", "接力活跃", "高标集中"], default="接力偏弱")
    tech = tech.reindex(price.index)
    slow = tech.rolling(60).mean()
    change = tech.pct_change(60, fill_method=None)
    votes = ((tech > slow).astype(int) + (tech.rolling(20).mean() > slow).astype(int)
             + (change > 0).astype(int) + change.gt(df.ret60, axis=0).astype(int))
    known = (slow.notna() & change.notna()).all(axis=1) & df.ret60.notna()
    df["tech_count"] = (votes >= 3).sum(axis=1).where(known)
    df["tech60"] = change.mean(axis=1, skipna=False)
    for col in tech:
        df[f"trend_{col}"] = votes[col].where(known)
    strong = df.tech_count >= 2
    df["style"] = np.select([~known | ~board_known, active & strong, strong, active, crowded],
                            ["未知", "趋势与接力并行", "趋势占优", "短线接力", "高标集中"], default="两者偏弱")
    return df


def continuation(lists, minimum=3):
    n, hit = [], []
    for today, tomorrow in zip(lists, lists.shift(-1)):
        if not isinstance(today, dict) or not isinstance(tomorrow, dict):
            n.append(np.nan)
            hit.append(np.nan)
        else:
            today = {k: h for k, h in today.items() if h >= minimum}
            n.append(len(today))
            hit.append(sum(tomorrow.get(k) == h + 1 for k, h in today.items()))
    return pd.Series(n, index=lists.index), pd.Series(hit, index=lists.index)


def strict_ladders(breadth):
    """仅用于稳健性检查。置空冲突日，保留交易日序列以免跨天误判晋级。"""
    return breadth.high.mask(breadth.top_mismatch | breadth.count_mismatch, None)


def forward_stats(frame, price, tech, leaders):
    df = frame.copy()
    p = price.reindex(frame.index)
    t = tech.reindex(frame.index)
    df["tech_next20"] = (t.shift(-20) / t - 1).mean(axis=1, skipna=False)
    df["index_next20"] = p.shift(-20) / p - 1
    df["excess_next20"] = df.tech_next20 - df.index_next20
    df["high_n"], df["high_hit"] = continuation(leaders.reindex(df.index))
    df["high5_n"], df["high5_hit"] = continuation(leaders.reindex(df.index), 5)
    return df


def average(series):
    return round(float(series.mean()), 8) if series.count() else None


def style_summary(df):
    n, hits = int(df.high_n.sum()), int(df.high_hit.sum())
    n5, hits5 = int(df.high5_n.sum()), int(df.high5_hit.sum())
    fields = ["amount", "amount_ratio", "limit_up", "lianban", "max_board", "broken_rate", "concentration",
              "width", "tech60", "ret60", "tech_next20", "excess_next20", "index_next20"]
    return dict(days=len(df), **{field: average(df[field]) for field in fields},
                strong=int((df.tech_count >= 2).sum()), active=int((df.board == "接力活跃").sum()),
                high5_n=n5, high5_hit=hits5, continuation5=round(hits5 / n5, 8) if n5 else None,
                high_days=int(df.high_n.count()), high_n=n, high_hit=hits,
                continuation=round(hits / n, 8) if n else None, tech_n=int(df.tech_next20.count()),
                tech_win=average(df.tech_next20.dropna() > 0),
                tech_beat=average(df.excess_next20.dropna() > 0))


def block_delta(df, field, a, b, size=20, simulations=2000):
    """同一批交易日反复抽连续区块，比较两个环境的差。保留同日相关和短期自相关。"""
    rng = np.random.default_rng(20261228)
    n = len(df)
    starts = rng.integers(0, n, (simulations, (n + size - 1) // size))
    draw = ((starts[:, :, None] + np.arange(size)) % n).reshape(simulations, -1)[:, :n]
    draw = np.vstack([np.arange(n), draw])

    def means(group, x, y):
        mask = (df[field] == group).to_numpy()
        x = np.where(mask, x.fillna(0).to_numpy(), 0)[draw].sum(axis=1)
        y = np.where(mask, y.fillna(0).to_numpy(), 0)[draw].sum(axis=1)
        return np.divide(x, y, out=np.full(len(draw), np.nan), where=y > 0)

    result = {}
    for key, numerator, denominator in [
        ("continuation", "high_hit", "high_n"), ("continuation5", "high5_hit", "high5_n"),
        ("lianban", "lianban", None), ("concentration", "concentration", None),
        ("tech_next20", "tech_next20", None), ("max_board", "max_board", None),
    ]:
        x = df[numerator]
        y = df[denominator] if denominator else x.notna().astype(int)
        diff = means(a, x, y) - means(b, x, y)
        result[key] = None
        if np.isfinite(diff[0]) and np.isfinite(diff[1:]).mean() >= .95:
            result[key] = [round(v, 8) for v in [float(diff[0]), *np.nanquantile(diff[1:], [.025, .975]).tolist()]]
    return result


def report(frame, p, t):
    grouped = {col: {k: style_summary(g) for k, g in frame.groupby(col)}
               for col in ["liquidity", "persistent", "state", "board", "style"]}
    grouped["trend"] = {k: style_summary(v) for k, v in frame.groupby(
        np.where(frame.tech_count >= 2, "强", "弱"))}
    grouped["macro_liquidity"] = {"·".join(k): style_summary(g)
                                  for k, g in frame.groupby(["state", "persistent"])}
    grouped["delta"] = {col: block_delta(frame, col, "缩量", "正常")
                        for col in ("liquidity", "persistent")}
    grouped["months"] = {}
    for key, g in frame.groupby(frame.index.strftime("%Y-%m")):
        before = p.index[p.index.get_loc(g.index[0]) - 1]
        last = g.index[-1]
        sector = (t.loc[last] / t.loc[before] - 1)
        grouped["months"][key] = dict(**style_summary(g), tech_return=float(sector.mean()),
                                     index_return=float(p.loc[last]/p.loc[before] - 1),
                                     tech_each=sector.to_dict(), states=g.state.value_counts().to_dict())
    return grouped


def generate(out, cache, online=False):
    p = checked(out / "prices" / f"{INDEX}.csv").set_index("date").close
    dates = p.loc[BEGIN:].index
    w, n = stock_width(out, p.index)
    t = tech_prices(out / "tech", online).reindex(p.index)
    if t.loc[MEMBERS:].isna().any().any() or t.shape[1] != 3:
        raise ValueError("科技 ETF 行情覆盖不足")
    b = capture_breadth(cache, dates, online)
    frame = rotation(p, w, t, b).loc[MEMBERS:].copy()
    frame["width_n"] = n
    if frame.index[0] != pd.Timestamp(MEMBERS) or (frame.state == "未知").any():
        raise ValueError("大盘样本覆盖不足")
    write_table(out / "environment.csv", frame.reset_index(), "沪深300、200股、科技ETF、连板网、三才聚、腾讯")
    obs = forward_stats(frame.loc[BEGIN:], p, t, b.high)
    styles = report(obs, p, t)
    screened = strict_ladders(b)
    strict = forward_stats(frame.loc[BEGIN:], p, t, screened)
    sensitivity = report(strict, p, t)
    styles["strict"] = dict(
        screened=int(b.high.count() - screened.count()), available=int(screened.count()),
        top_mismatch=int(b.top_mismatch.sum()), count_mismatch=int(b.count_mismatch.sum()),
        **{key: sensitivity[key] for key in ("delta", "months", "liquidity", "persistent", "macro_liquidity")},
    )
    for key in ("high_n", "high_hit", "high5_n", "high5_hit"):
        obs[f"strict_{key}"] = strict[key]
    write_table(out / "observations.csv", obs.reset_index(), "事后验证，禁止用于打分")
    write_json(out / "styles.json", styles)
    print(len(obs), "个交易日，台账", b.source.value_counts().to_dict(), "有效梯队", b.high.count())
    print(obs.iloc[-1][["state", "width", "liquidity", "persistent", "tech_count", "board", "style"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="收盘环境与后续表现分开落盘")
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    generate(args.out, args.cache or args.out / "breadth", args.online)
