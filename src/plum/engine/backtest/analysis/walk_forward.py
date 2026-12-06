"""滚动再训练（walk-forward）：每次只用已实现的标签拟合，预测其后一段。

一次性「样本内拟合、样本外预测」隐含一个假设：三年前的系数往后一直成立。滚动再训练把它换掉——
在每个重拟合日，训练集只收 ``t1 < 重拟合日 − embargo`` 的行（标签已经落地，不是未来信息），
用这批样本按 ``fraction × 该批权重和`` 换算正则强度，再预测到下一个重拟合日为止。

正则强度不在这里做 CV：每次重拟合都跑一遍 purged k-fold，成本 ×折数，且折内样本更少。
``fraction`` 由一次性选择阶段（``fit_selected``）定下来，滚动阶段沿用它。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .model_selection import prepare_samples, sample_arrays
from .rank_model import fit_ridge, ridge_predict

DEFAULT_STEP_MONTHS = 12
DEFAULT_FRACTION = 0.1
MIN_TRAIN = 200


def refit_dates(first: pd.Timestamp, last: pd.Timestamp, step_months: int) -> list[pd.Timestamp]:
    """从 first 起每 step_months 个月一个重拟合日，不超过 last。"""
    if step_months < 1:
        raise ValueError(f"重拟合间隔至少 1 个月：{step_months}")
    dates: list[pd.Timestamp] = []
    current = pd.Timestamp(first)
    while current <= last:
        dates.append(current)
        current = pd.Timestamp(current + pd.DateOffset(months=step_months))
    return dates


def walk_forward_predictions(
    frame: pd.DataFrame,
    features: Sequence[str],
    *,
    start: str | pd.Timestamp,
    step_months: int = DEFAULT_STEP_MONTHS,
    fraction: float = DEFAULT_FRACTION,
    min_train: int = MIN_TRAIN,
    embargo_days: int = 0,
) -> pd.DataFrame:
    """滚动预测：返回带 ``prediction`` 列的样本表，只保留 start 之后的行。"""
    names = list(features)
    usable = prepare_samples(frame, names)
    if usable.empty:
        return usable.assign(prediction=pd.Series(dtype="float64"))
    dates = usable["datetime"].to_numpy("datetime64[ns]")
    ends = usable["t1"].to_numpy("datetime64[ns]")
    stamps = refit_dates(pd.Timestamp(start), pd.Timestamp(dates[-1]), step_months)
    stops = [*stamps[1:], None]
    values = np.full(len(usable), np.nan)
    for stamp, stop in zip(stamps, stops, strict=True):
        window = dates >= np.datetime64(stamp)
        if stop is not None:
            window &= dates < np.datetime64(stop)
        cutoff = np.datetime64(pd.Timestamp(stamp) - pd.Timedelta(days=embargo_days))
        settled = ends < cutoff
        if int(settled.sum()) < min_train or not bool(window.any()):
            continue
        train = usable.iloc[np.flatnonzero(settled)]
        x_train, y, weight = sample_arrays(train, names)
        fit = fit_ridge(
            x_train, y,
            sample_weight=weight,
            alpha=fraction * float(weight.sum()),
            features=tuple(names),
        )
        rows = np.flatnonzero(window)
        values[rows] = ridge_predict(fit, usable.iloc[rows][names].to_numpy(dtype="float64"))
    out = usable.assign(prediction=values)
    return out[~np.isnan(values)].sort_values(["datetime", "symbol"]).reset_index(drop=True)
