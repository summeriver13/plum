"""重叠标签的样本权重（AFML 第 4 章）。

三重障碍的标签天然重叠：持仓期内每天都在产生新事件，同一段价格被重复计入训练。
不降权会让「样本数」虚高，显著性检查跟着虚高——一条贯穿全年的信号可能只对应
几十个独立区间。

平均唯一性（average uniqueness）：并发数 c_t 是覆盖 t 的标签条数，第 i 条标签的
权重 = 它跨度内 1/c_t 的均值。互不重叠的标签得 1，两条区间完全相同的标签各得 0.5。

**面板必须按标的分组算并发**（`groups`）。把所有标的的标签放进一个池子数并发是错的：
同一天不同公司的标签不是同一段价格的重复计入，它们是独立信息。混作一池时并发数被放大千倍，
每条标签的权重会低到千分之一，有效样本数甚至比标的数还少；按标的分组后权重约 1/持有期，
有效样本数 ≈ 标的数 × 独立持有期数，这才是面板的真实信息量。
不分组的口径（AFML 原式）只适合单标的时序研究。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FloatArray = np.ndarray[Any, np.dtype[np.float64]]


def average_uniqueness(
    starts: Any,
    ends: Any,
    calendar: pd.DatetimeIndex | None = None,
    groups: Any = None,
) -> FloatArray:
    """每条标签在其区间内的平均唯一性。

    starts / ends 收 DatetimeIndex、日期字符串序列或 Series 都行（内部统一转）；
    groups 给了就按组分别算并发（面板传标的代码），不给则全池一起算。
    calendar 传交易日历按交易日算并发（推荐，湖里的 calendar 数据集就是），
    不传则按工作日近似——样本很长时差别可忽略，短样本别依赖缺省值。
    """
    begin = pd.DatetimeIndex(starts)
    finish = pd.DatetimeIndex(ends)
    if len(begin) != len(finish):
        raise ValueError(f"starts 与 ends 长度不一致：{len(begin)} vs {len(finish)}")
    if len(begin) == 0:
        return np.empty(0, dtype="float64")
    if (finish < begin).any():
        raise ValueError("有标签的结束时间早于开始时间")
    keys = None if groups is None else np.asarray(groups)
    if keys is not None and keys.size != begin.size:
        raise ValueError(f"groups 与标签条数不一致：{keys.size} vs {begin.size}")
    grid = _grid(begin, finish, calendar)
    if keys is None:
        return _uniqueness(begin, finish, grid)
    frame = pd.DataFrame({"begin": begin, "finish": finish, "group": keys})
    weights = np.zeros(begin.size, dtype="float64")
    for _, part in frame.groupby("group", sort=False):
        weights[part.index.to_numpy()] = _uniqueness(
            pd.DatetimeIndex(part["begin"]),
            pd.DatetimeIndex(part["finish"]),
            grid,
        )
    return weights


def add_uniqueness(
    labels: pd.DataFrame,
    calendar: pd.DatetimeIndex | None = None,
    by: str | None = "symbol",
) -> pd.DataFrame:
    """给拼接后的标签表按区间重叠补 weight 列。

    by 是分组列（面板用标的），默认 "symbol"；传 None 取全池并发的 AFML 原式。
    """
    if labels.empty:
        return labels.assign(weight=pd.Series(dtype="float64"))
    groups = None if by is None or by not in labels.columns else labels[by]
    weights = average_uniqueness(
        pd.DatetimeIndex(labels["t0"]),
        pd.DatetimeIndex(labels["t1"]),
        calendar,
        groups,
    )
    return labels.assign(weight=weights)


def _uniqueness(
    begin: pd.DatetimeIndex,
    finish: pd.DatetimeIndex,
    grid: pd.DatetimeIndex,
) -> FloatArray:
    """同一池子内的平均唯一性：并发数由区间端点差分得到，再用前缀和取区间均值。"""
    low = grid.searchsorted(begin, side="left").astype(np.intp)
    high = (grid.searchsorted(finish, side="right") - 1).astype(np.intp)
    if (high < low).any():
        raise ValueError("有标签的区间完全落在日历之外")
    delta = np.zeros(grid.size + 1, dtype="float64")
    np.add.at(delta, low, 1.0)
    np.add.at(delta, high + 1, -1.0)
    concurrency = np.cumsum(delta)[:-1]
    inverse = np.divide(
        1.0, concurrency, out=np.zeros_like(concurrency), where=concurrency > 0
    )
    prefix = np.concatenate(([0.0], np.cumsum(inverse)))
    return (prefix[high + 1] - prefix[low]) / (high - low + 1.0)


def _grid(
    begin: pd.DatetimeIndex,
    finish: pd.DatetimeIndex,
    calendar: pd.DatetimeIndex | None,
) -> pd.DatetimeIndex:
    if calendar is not None:
        return pd.DatetimeIndex(pd.DatetimeIndex(calendar).sort_values())
    return pd.date_range(begin.min().normalize(), finish.max().normalize(), freq="B")
