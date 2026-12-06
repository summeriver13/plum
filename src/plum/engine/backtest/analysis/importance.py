"""特征重要性：MDA（乱序折外跌幅）与 SFI（单特征折外得分）。

系数不能当重要性：特征互相相关时权重会互相摊薄，「谁在起作用」读不出来。AFML 第 8 章的两个做法
都只看样本外表现：

- **MDA**（mean decrease accuracy）：模型照常拟合，在折外把某一列特征按日期内乱序——每天的截面
  分布不变、只打断它与收益的对应关系——再看准则掉多少。跌得多就是真重要，跌 0 或为负说明模型
  没靠它。
- **SFI**（single feature importance）：只用一列在折内重拟合、折外打分。它看不见替代效应（两列
  同源时各自都能打高分），适合先筛掉单枪匹马也没有解释力的列。

准则与 ``model_selection.py`` 同一套：折外前 20% 的净收益（扣该腿换手成本），也可切截面 IC。
正则强度按 ``fraction × 该折权重和`` 换算，与选择阶段同一口径。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from .crossval import DEFAULT_SPLITS, purged_folds
from .model_selection import (
    DEFAULT_COST_BP,
    DEFAULT_CRITERION,
    prepare_samples,
    sample_arrays,
    score_fold,
)
from .rank_model import DEFAULT_QUANTILE, fit_ridge, ridge_predict

METHODS: tuple[str, ...] = ("mda", "sfi")
SCORE_NAMES = {"mda": "折外跌幅", "sfi": "折外单因素得分"}
DEFAULT_REPEATS = 3
DEFAULT_SEED = 0
Scorer = Callable[[pd.DataFrame, Any], float]


@dataclass(frozen=True)
class _Fold:
    """一折的输入：折内拟合用的自变量与权重，折外打分用的自变量与样本表。"""

    train_x: Any
    test_x: Any
    y: Any
    weight: Any
    test: pd.DataFrame
    alpha: float


def feature_importance(
    frame: pd.DataFrame,
    features: Sequence[str],
    *,
    method: str = "mda",
    fraction: float = 1.0,
    n_splits: int = DEFAULT_SPLITS,
    embargo_pct: float = 0.0,
    criterion: str = DEFAULT_CRITERION,
    quantile: float = DEFAULT_QUANTILE,
    count: int | None = None,
    cost_bp: float = DEFAULT_COST_BP,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
) -> pd.Series:
    """按 method 算每列的重要性（降序）；``fraction`` 是正则强度相对权重和的倍数。"""
    if method not in METHODS:
        raise ValueError(f"方法只能是 {METHODS}：{method}")
    if repeats < 1:
        raise ValueError(f"乱序次数至少 1：{repeats}")
    names = list(features)
    usable = prepare_samples(frame, names, needs_forward=criterion == "top")
    folds = purged_folds(
        usable["t0"].to_numpy("datetime64[ns]"),
        usable["t1"].to_numpy("datetime64[ns]"),
        n_splits,
        embargo_pct,
    )
    def scorer(test: pd.DataFrame, predicted: Any) -> float:
        return score_fold(criterion, test, predicted, quantile=quantile, cost_bp=cost_bp, count=count)
    rng = np.random.default_rng(seed)
    collected: dict[str, list[float]] = {name: [] for name in names}
    for fold in folds:
        train = usable.iloc[fold.train]
        test = usable.iloc[fold.test]
        train_x, y, weight = sample_arrays(train, names)
        packed = _Fold(
            train_x=train_x,
            test_x=test[names].to_numpy(dtype="float64"),
            y=y,
            weight=weight,
            test=test,
            alpha=fraction * float(weight.sum()),
        )
        if method == "sfi":
            scores = _sfi_scores(packed, names, scorer)
        else:
            scores = _mda_scores(packed, names, scorer, repeats=repeats, rng=rng)
        for name, value in scores.items():
            collected[name].append(value)
    series = pd.Series(
        {name: _finite_mean(values) for name, values in collected.items()},
        name=SCORE_NAMES[method],
    )
    return series.sort_values(ascending=False)


def _sfi_scores(fold: _Fold, names: list[str], score: Scorer) -> dict[str, float]:
    """每列单独重拟合一次：单枪匹马的折外得分，看不见替代效应。"""
    result: dict[str, float] = {}
    for index, name in enumerate(names):
        fit = fit_ridge(
            fold.train_x[:, [index]], fold.y,
            sample_weight=fold.weight,
            alpha=fold.alpha,
            features=(name,),
        )
        result[name] = score(fold.test, ridge_predict(fit, fold.test_x[:, [index]]))
    return result


def _mda_scores(
    fold: _Fold, names: list[str], score: Scorer, *, repeats: int, rng: Any
) -> dict[str, float]:
    """每列在折外乱序 repeats 次：基准得分减乱序得分，平均就是该列贡献。"""
    fit = fit_ridge(
        fold.train_x, fold.y,
        sample_weight=fold.weight,
        alpha=fold.alpha,
        features=tuple(names),
    )
    baseline = score(fold.test, ridge_predict(fit, fold.test_x))
    dates = fold.test["datetime"].to_numpy()
    result: dict[str, float] = {}
    for index, name in enumerate(names):
        drops: list[float] = []
        for _ in range(repeats):
            scrambled = fold.test_x.copy()
            scrambled[:, index] = _shuffle_within_date(fold.test_x[:, index], dates, rng)
            drops.append(baseline - score(fold.test, ridge_predict(fit, scrambled)))
        result[name] = float(np.mean(drops))
    return result


def _shuffle_within_date(values: Any, dates: Any, rng: Any) -> Any:
    """只在同一天的截面内打乱：保住当天的分布，只打断特征与收益的对应关系。"""
    frame = pd.DataFrame({"date": dates, "value": values})
    grouped = frame.groupby("date", sort=False)["value"]
    frame["value"] = grouped.transform(lambda part: rng.permutation(part.to_numpy()))
    return frame["value"].to_numpy(dtype="float64")


def _finite_mean(values: list[float]) -> float:
    clean = np.asarray(values, dtype="float64")
    finite = clean[~np.isnan(clean)]
    return float(finite.mean()) if finite.size else 0.0
