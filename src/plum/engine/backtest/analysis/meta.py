"""元标签与仓位（AFML 3.6 / 10）：二级模型判「一级模型的这一笔会不会赚」，据此过滤或缩放。

一级模型（截面排序）只决定买哪些名字，这里再加一层：用同一批特征拟合「选中名字的收益是否为正」
的 0/1 目标，得到二级分数，转成日期内分位当概率代理，再用 AFML 10.3 的公式折成仓位
``2Φ(z) − 1``（z 由概率换算，p ≤ 1/2 记 0）。三种落法：``filter`` 只留 p > 1/2 的名字并等权，
``prob`` 在选中名字间按概率配比（满额），``gross`` 按概率缩放每个名字（不足额留现金）。

概率只是分位代理，不是校准过的概率：二级分数做岭回归，尺度随正则强度压缩，绝对值不可信，
次序可信。所以仓位是「相对信心」，不是「下注期望值」。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ._stats import norm_cdf
from .model_selection import prepare_samples, sample_arrays
from .rank_model import DEFAULT_QUANTILE, fit_ridge, ridge_predict, top_quantile_rows

META = "meta"
TARGET = "target"
MODES = ("filter", "prob", "gross")
DEFAULT_MODE = "filter"
MIN_PROBABILITY = 0.5
MIN_LABELS = 100
EDGE = 1e-6


@dataclass(frozen=True)
class MetaResult:
    """样本外的仓位曲线与几个读数。"""

    curve: pd.DataFrame
    dropped: float
    exposure: float
    hit_rate: float


def selected_names(frame: pd.DataFrame, quantile: float = DEFAULT_QUANTILE) -> pd.DataFrame:
    """一级模型当日分数前 quantile 的行。"""
    return top_quantile_rows(frame, quantile=quantile)


def meta_labels(frame: pd.DataFrame, quantile: float = DEFAULT_QUANTILE, *, relative: bool = False) -> pd.DataFrame:
    """被选中的名字打 0/1：relative 时对「当日全池等权收益」取超额，否则只判正负。"""
    held = selected_names(frame, quantile)
    pool = frame.groupby("datetime")["forward"].transform("mean") if relative else 0.0
    return held.assign(meta=((held["forward"] - pool) > 0.0).astype("float64"))


def bet_size(probability: Any) -> np.ndarray:
    """AFML 10.3：z = (p − 0.5) / √(p(1−p))，仓位 = 2Φ(z) − 1，p ≤ 0.5 记 0。"""
    p = np.clip(np.asarray(probability, dtype="float64"), EDGE, 1.0 - EDGE)
    z = (p - 0.5) / np.sqrt(p * (1.0 - p))
    size = np.array([2.0 * norm_cdf(float(value)) - 1.0 for value in z])
    return np.clip(size, 0.0, 1.0)


def run_meta(
    inside: pd.DataFrame,
    outside: pd.DataFrame,
    features: Sequence[str],
    *,
    mode: str = DEFAULT_MODE,
    quantile: float = DEFAULT_QUANTILE,
    cost_bp: float = 0.0,
    fraction: float = 0.1,
    relative: bool = False,
) -> MetaResult:
    """样本内拟合二级模型，样本外按 mode 落成仓位曲线。"""
    if mode not in MODES:
        raise ValueError(f"仓位模式只能是 {MODES}：{mode}")
    names = list(features)
    train = meta_labels(inside, quantile, relative=relative).drop(columns=[TARGET], errors="ignore").rename(columns={META: TARGET})
    usable = prepare_samples(train, names)
    x, y, weight = sample_arrays(usable, names)
    fit = fit_ridge(
        x, y,
        sample_weight=weight,
        alpha=fraction * float(weight.sum()),
        features=tuple(names),
    )
    held = selected_names(outside, quantile)
    pool = outside.groupby("datetime")["forward"].transform("mean")
    scores = ridge_predict(fit, held[names].to_numpy(dtype="float64"))
    probability = _percentile(pd.Series(scores), held["datetime"])
    weights = _weights(held, probability, mode)
    curve = _curve(weights, _forward(outside, weights.index, weights.columns), cost_bp)
    kept = float((bet_size(probability) > 0.0).mean())
    return MetaResult(
        curve=curve,
        dropped=1.0 - kept,
        exposure=float(curve["exposure"].mean()),
        hit_rate=float((held["forward"] > (pool.loc[held.index] if relative else 0.0)).mean()),
    )


def _percentile(scores: pd.Series, dates: pd.Series) -> pd.Series:
    """日期内分位当概率代理：分数只保次序，绝对尺度随正则强度变。"""
    frame = pd.DataFrame({"score": scores.to_numpy(), "datetime": dates.to_numpy()})
    ranks = frame.groupby("datetime")["score"].rank(pct=True)
    return pd.Series(np.clip(ranks.to_numpy(dtype="float64"), EDGE, 1.0 - EDGE), index=scores.index)


def _weights(held: pd.DataFrame, probability: pd.Series, mode: str) -> pd.DataFrame:
    size = bet_size(probability.to_numpy())
    part = held.assign(w=size)
    if mode == "filter":
        part = part[part["w"] > 0.0]
        part = part.assign(w=1.0 / part.groupby("datetime")["symbol"].transform("size"))
    elif mode == "prob":
        total = part.groupby("datetime")["w"].transform("sum")
        part = part.assign(w=part["w"] / total.where(total > 0.0, 1.0))
    else:
        part = part.assign(w=part["w"] / part.groupby("datetime")["symbol"].transform("size"))
    return part.set_index(["datetime", "symbol"])["w"].unstack().fillna(0.0)


def _forward(outside: pd.DataFrame, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    matrix = outside.set_index(["datetime", "symbol"])["forward"].unstack()
    return matrix.reindex(index=index, columns=columns).fillna(0.0)


def _curve(weights: pd.DataFrame, forward: pd.DataFrame, cost_bp: float) -> pd.DataFrame:
    gross = (weights * forward).sum(axis=1)
    change = weights.diff().fillna(weights)
    turnover = change.abs().sum(axis=1) / 2.0
    return pd.DataFrame(
        {
            "exposure": weights.sum(axis=1),
            "gross": gross,
            "turnover": turnover,
            "net": gross - turnover * cost_bp / 1e4,
        }
    )
