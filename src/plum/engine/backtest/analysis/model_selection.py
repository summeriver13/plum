"""用 purged k-fold 在样本内挑岭回归的正则强度。

手定的 alpha 没有依据，做法是把样本内再切折——按标签区间 purge 掉与测试块重叠的样本、再留一段
embargo（切分逻辑在 ``crossval.py``）——用折外的组合收益挑参数，样本外只留一次（AFML 第 7 章）。

准则按**折外前 20% 的净收益**挑，与真实目标同向。两个更顺手的替代都试过、都不行：折外 MSE 在 ±1
标签的低信噪比下随正则单调下降（照它挑永远挑最大，等于把权重压平）；全截面折外 IC 的区分度不足
——候选之间 IC 差 0.001 就够换掉几个百分点的样本外年化，而折间 IC 本身从 +0.04 到 +0.20，
噪声比要区分的信号大一个量级。

候选值用**相对单位**：惩罚项与特征二阶矩同量纲，z-score 过后的特征 ``XᵀWX`` 对角约等于权重和
``Σw``，所以 alpha 只有相对 ``Σw`` 才可比。绝对网格 0.1~1000 在几万行的样本内只相当于数据项的几个百分点，
四个数量级看起来全是平局；真正的转折在 ``Σw`` 的十倍量级以上——再往上权重被压到接近 0，
模型退化成均值。故网格以权重和的倍数给出，
每折按该折自己的 ``Σw`` 换算绝对 alpha。

样本表契约：``datetime`` / ``symbol`` / ``t0`` / ``t1`` / ``target`` / ``weight`` + 特征列，
默认准则另需 ``forward``（该期实际持有收益）。target 是回归目标（排序任务用 ±1 标签），weight 是
重叠降权后的样本权重，forward 是给组合打分用的真实收益。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .crossval import DEFAULT_SPLITS, purged_folds
from .rank_model import (
    DEFAULT_QUANTILE,
    RidgeFit,
    fit_ridge,
    net_returns,
    rank_ic,
    ridge_predict,
)

ALPHA_FRACTIONS: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
TARGET = "target"
WEIGHT = "weight"
FORWARD = "forward"
REQUIRED_COLUMNS = ("datetime", "symbol", "t0", "t1", TARGET, WEIGHT)
CRITERIA: tuple[str, ...] = ("top", "ic")
DEFAULT_CRITERION = "top"
DEFAULT_COST_BP = 20.0
SCORE_NAMES = {"top": "折外前 20% 净收益", "ic": "折外 IC"}


@dataclass(frozen=True)
class SelectionResult:
    """挑出的正则强度与每个候选的折外指标。

    ``fraction`` 是相对权重和的倍数，``alpha`` 是它在全样本内换算出的绝对值；``scores`` 是准则
    （``criterion``）的候选表，``ic`` / ``mse`` 只作对照，``fold_scores`` 是选中候选在各折上的值。
    """

    fraction: float
    alpha: float
    criterion: str
    scores: pd.Series
    ic: pd.Series
    mse: pd.Series
    fold_scores: tuple[float, ...]
    folds: int
    samples: int


def select_alpha(
    frame: pd.DataFrame,
    features: Sequence[str],
    fractions: Sequence[float] = ALPHA_FRACTIONS,
    *,
    n_splits: int = DEFAULT_SPLITS,
    embargo_pct: float = 0.0,
    criterion: str = DEFAULT_CRITERION,
    quantile: float = DEFAULT_QUANTILE,
    cost_bp: float = DEFAULT_COST_BP,
    count: int | None = None,
) -> SelectionResult:
    """按时间切 n_splits 折，逐折拟合、折外打分，返回折外准则最高的倍数。"""
    if not fractions:
        raise ValueError("至少要给一个候选 alpha")
    if criterion not in CRITERIA:
        raise ValueError(f"准则只能是 {CRITERIA}：{criterion}")
    usable = prepare_samples(frame, features, needs_forward=criterion == "top")
    x, y, weight = sample_arrays(usable, features)
    folds = purged_folds(
        usable["t0"].to_numpy("datetime64[ns]"),
        usable["t1"].to_numpy("datetime64[ns]"),
        n_splits,
        embargo_pct,
    )
    mse: dict[float, list[float]] = {float(item): [] for item in fractions}
    ic: dict[float, list[float]] = {float(item): [] for item in fractions}
    top: dict[float, list[float]] = {float(item): [] for item in fractions}
    for fold in folds:
        scale = float(weight[fold.train].sum())
        test = usable.iloc[fold.test]
        for alpha in mse:
            fit = fit_ridge(
                x[fold.train], y[fold.train],
                sample_weight=weight[fold.train],
                alpha=alpha * scale,
                features=tuple(features),
            )
            predicted = ridge_predict(fit, x[fold.test])
            mse[alpha].append(_weighted_mse(y[fold.test], predicted, weight[fold.test]))
            ic[alpha].append(score_fold("ic", test, predicted))
            if criterion == "top":
                top[alpha].append(score_fold("top", test, predicted, quantile=quantile, cost_bp=cost_bp, count=count))
    ics = {key: _nanmean(value) for key, value in ic.items()}
    grouped = top if criterion == "top" else ic
    scores = {key: _nanmean(value) for key, value in grouped.items()}
    if all(np.isnan(value) for value in scores.values()):
        raise ValueError("每折都打不出分，挑不了 alpha：检查截面厚度或前 20% 的样本数")
    best = max(scores, key=lambda key: scores[key])
    return SelectionResult(
        fraction=best,
        alpha=best * float(weight.sum()),
        criterion=criterion,
        scores=pd.Series(scores, name=SCORE_NAMES[criterion]),
        ic=pd.Series(ics, name="折外 IC"),
        mse=pd.Series({key: float(np.mean(value)) for key, value in mse.items()}, name="折外 MSE"),
        fold_scores=tuple(grouped[best]),
        folds=len(folds),
        samples=len(usable),
    )


def fit_selected(
    frame: pd.DataFrame,
    features: Sequence[str],
    fractions: Sequence[float] = ALPHA_FRACTIONS,
    *,
    n_splits: int = DEFAULT_SPLITS,
    embargo_pct: float = 0.0,
    criterion: str = DEFAULT_CRITERION,
    quantile: float = DEFAULT_QUANTILE,
    cost_bp: float = DEFAULT_COST_BP,
    count: int | None = None,
) -> tuple[RidgeFit, SelectionResult]:
    """挑出倍数后在全样本内重拟合，返回 (拟合结果, 选择过程)。"""
    result = select_alpha(
        frame,
        features,
        fractions,
        n_splits=n_splits,
        embargo_pct=embargo_pct,
        criterion=criterion,
        quantile=quantile,
        cost_bp=cost_bp,
        count=count,
    )
    usable = prepare_samples(frame, features, needs_forward=result.criterion == "top")
    x, y, weight = sample_arrays(usable, features)
    fit = fit_ridge(
        x, y, sample_weight=weight, alpha=result.alpha, features=tuple(features)
    )
    return fit, result


def prepare_samples(
    frame: pd.DataFrame, features: Sequence[str], *, needs_forward: bool = False
) -> pd.DataFrame:
    """校验列、丢缺值、按 (t0, symbol) 稳定排序——purged_folds 要求时间单调。"""
    required = [*REQUIRED_COLUMNS, *features, *([FORWARD] if needs_forward else [])]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"缺少列：{missing}")
    usable = frame.dropna(subset=required[3:]).sort_values(
        ["t0", "symbol"], kind="stable"
    )
    if usable.empty:
        raise ValueError("样本全被缺值清空")
    return usable


def sample_arrays(
    usable: pd.DataFrame, features: Sequence[str]
) -> tuple[Any, Any, Any]:
    x = usable[list(features)].to_numpy(dtype="float64")
    y = usable[TARGET].to_numpy(dtype="float64")
    weight = usable[WEIGHT].to_numpy(dtype="float64")
    return x, y, weight


def _nanmean(values: list[float]) -> float:
    """全 nan 时返回 nan 而不报警告：截面太薄的折就是不参与平均。"""
    clean = np.asarray(values, dtype="float64")
    finite = clean[~np.isnan(clean)]
    return float(np.mean(finite)) if finite.size else float("nan")


def _weighted_mse(target: Any, predicted: Any, weight: Any) -> float:
    error = (predicted - target) ** 2
    total = float(np.sum(weight))
    return float(np.sum(error * weight) / total) if total > 0 else float(np.mean(error))


def score_fold(
    criterion: str,
    test: pd.DataFrame,
    predicted: Any,
    *,
    quantile: float = DEFAULT_QUANTILE,
    cost_bp: float = DEFAULT_COST_BP,
    count: int | None = None,
) -> float:
    """折外得分（越大越好）：top 取前 20%（或前 count 只）净收益均值，ic 取截面 IC；样本不足返回 nan。"""
    if criterion not in CRITERIA:
        raise ValueError(f"准则只能是 {CRITERIA}：{criterion}")
    column = FORWARD if criterion == "top" else TARGET
    scored = pd.DataFrame(
        {
            "datetime": test["datetime"].to_numpy(),
            "symbol": test["symbol"].to_numpy(),
            "prediction": predicted,
            "forward": test[column].to_numpy(),
        }
    )
    if scored.empty:
        return float("nan")
    try:
        if criterion == "ic":
            return rank_ic(scored)
        net = net_returns(scored, quantile=quantile, cost_bp=cost_bp, count=count)
    except ValueError:
        return float("nan")
    return float(net.mean()) if net.size else float("nan")
