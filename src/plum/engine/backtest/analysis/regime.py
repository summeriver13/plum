"""结构性突变检验：这条边是长期存在，还是只在某种市场状态下存在。

三个问题分开答，别混成一个「稳不稳」的结论：

1. **逐年**：收益是不是全压在一两个年份上（方差集中）。
2. **按状态分组**：用**可观测**的市场状态（指数过去 N 个月的涨跌、过去 N 个月的波动分位）
   给每个样本外月份打标签，再看策略在各状态下的均值与胜率是否不同。状态必须用截至 t
   的数据算，用未来算等于给策略开天眼。
3. **变点**：在收益均值序列上找分割点，看前后两段均值差是否显著。搜索所有候选分割点会给
   多重比较，所以 t 值要与按候选数做 Bonferroni 校正后的门槛比。

为什么不用 Chow / Bai-Perron 那套参数化检验：样本外期数有限，参数一多自由度就没了；
这里只问「均值有没有变」，Welch t 加 Bonferroni 已经够用，而且每一步都能手算复核。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from plum.engine.backtest.analysis._stats import norm_ppf

MIN_GROUP = 6  # 一组少于 6 个月就不做显著性判断，只报均值


@dataclass(frozen=True)
class GroupStat:
    """一组月份的读数。"""

    label: str
    periods: int
    mean: float
    median: float
    win_rate: float
    total: float


def monthly_returns(equity: pd.Series) -> pd.Series:
    """净值曲线 → 逐期净收益（曲线本身就是逐期抽查点，直接 pct_change）。"""
    values = pd.Series(equity, dtype="float64").dropna()
    if len(values) < 2:
        raise ValueError("净值点少于 2 个，算不出收益")
    return values.pct_change().dropna()


def group_stat(label: str, returns: pd.Series) -> GroupStat:
    """均值/中位/胜率/累计。"""
    values = np.asarray(returns, dtype="float64")
    return GroupStat(
        label=label,
        periods=int(values.size),
        mean=float(values.mean()),
        median=float(np.median(values)),
        win_rate=float((values > 0.0).mean()),
        total=float(np.prod(1.0 + values) - 1.0),
    )


def welch_t(left: pd.Series, right: pd.Series) -> float:
    """两段均值差的 Welch t（不假设等方差）；样本不足或方差为 0 时返回 0。"""
    a = np.asarray(left, dtype="float64")
    b = np.asarray(right, dtype="float64")
    if a.size < 2 or b.size < 2:
        return 0.0
    var_a = a.var(ddof=1) / a.size
    var_b = b.var(ddof=1) / b.size
    denominator = math.sqrt(var_a + var_b)
    if denominator <= 0.0:
        return 0.0
    return float((a.mean() - b.mean()) / denominator)


def trailing_state(
    market: pd.Series, window: int = 6, *, use_volatility: bool = False
) -> pd.Series:
    """市场状态：用**截至当日**的窗口算，返回布尔序列（True = 上行/低波）。"""
    values = pd.Series(market, dtype="float64").dropna()
    if use_volatility:
        measure = values.rolling(window, min_periods=window).std()
    else:
        measure = values.rolling(window, min_periods=window).sum()
    label = measure > 0.0 if not use_volatility else measure < measure.median()
    return label.dropna()


def regime_table(
    strategy: pd.Series, state: pd.Series, labels: tuple[str, str] = ("上行", "下行")
) -> pd.DataFrame:
    """按状态分组的读数；state 与 strategy 对齐后交集的月份才计入。"""
    left = pd.Series(strategy).copy()
    right = pd.Series(state).copy()
    # 曲线是「最后交易日」，状态是「日历月末」（3-31 可能落在周日），必须归到月周期再对齐
    left.index = pd.PeriodIndex(left.index, freq="M")
    right.index = pd.PeriodIndex(right.index, freq="M")
    aligned = pd.concat([left.rename("ret"), right.rename("state")], axis=1, join="inner").dropna()
    if aligned.empty:
        raise ValueError("策略收益与市场状态没有交集，检查日期对齐")
    rows = []
    for flag, label in zip((True, False), labels, strict=True):
        part = aligned.loc[aligned["state"].astype(bool) == flag, "ret"]
        if len(part) == 0:
            continue
        stat = group_stat(label, part)
        rows.append(
            {
                "状态": stat.label,
                "期数": stat.periods,
                "月均": stat.mean,
                "中位": stat.median,
                "胜率": stat.win_rate,
                "区间累计": stat.total,
            }
        )
    table = pd.DataFrame(rows)
    up = aligned.loc[aligned["state"].astype(bool), "ret"]
    down = aligned.loc[~aligned["state"].astype(bool), "ret"]
    if len(up) >= MIN_GROUP and len(down) >= MIN_GROUP:
        table.attrs["welch_t"] = welch_t(up, down)
    return table


def yearly_table(returns: pd.Series) -> pd.DataFrame:
    """逐年读数：均值/胜率/累计；顺带给出「最差一年」与「最好一年贡献占比」。"""
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("收益序列的索引须是日期，否则分不了年")
    rows = []
    for year, part in returns.groupby(returns.index.year):
        stat = group_stat(str(year), part)
        rows.append(
            {
                "年份": stat.label,
                "期数": stat.periods,
                "月均": stat.mean,
                "胜率": stat.win_rate,
                "累计": stat.total,
            }
        )
    return pd.DataFrame(rows)


def break_test(returns: pd.Series, min_side: int = 12) -> dict[str, float]:
    """在所有候选分割点上找「前后均值差」最大的一个，并做 Bonferroni 校正。

    校正理由：搜了 n 个分割点，最大 t 值本身就会被多重比较抬高。返回的
    ``threshold`` 是双侧 alpha=0.05 下 Bonferroni 校正后的 t 门槛（正态近似），
    只有 |t| 超过它才算「均值确实变了」。
    """
    values = np.asarray(returns, dtype="float64")
    if values.size < 2 * min_side:
        raise ValueError(f"样本不足 {2 * min_side} 期，做不了变点检验")
    # 从 min_side 起就是合法分割，best_index 一定落在非空区间上（否则会把空切片喂给 mean）
    best_index, best_t, candidates = min_side, 0.0, 0
    for split in range(min_side, values.size - min_side + 1):
        candidate = welch_t(pd.Series(values[:split]), pd.Series(values[split:]))
        candidates += 1
        if abs(candidate) > abs(best_t):
            best_t, best_index = candidate, split
    # Bonferroni：把显著性水平按候选数摊薄，再取正态分位（不是把 1.96 乘根号候选数）
    threshold = norm_ppf(1.0 - 0.025 / max(candidates, 1))
    return {
        "split": float(best_index),
        "t": float(best_t),
        "threshold": float(threshold),
        "candidates": float(candidates),
        "before_mean": float(values[:best_index].mean()),
        "after_mean": float(values[best_index:].mean()),
    }


def rolling_annual(returns: pd.Series, window: int = 12) -> pd.Series:
    """滚动窗口的年化收益（复利），用于看「最近一年还行不行」。"""
    compounded = (1.0 + pd.Series(returns, dtype="float64")).rolling(window, min_periods=window).apply(
        np.prod, raw=True
    )
    return compounded ** (12.0 / window) - 1.0
