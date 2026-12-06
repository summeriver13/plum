"""自实现 GBDT 的测试：能学到非线性、尊重样本权重、可复现、参数校验。"""

from __future__ import annotations

import numpy as np
import pytest

from plum.engine.backtest.analysis.gbdt import (
    DEFAULT_MIN_SAMPLES,
    fit_gbdt,
    predict_gbdt,
    predict_tree,
)


def _synthetic(size: int = 4000, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """y 是 x0 的阶跃函数：线性模型学不到，树能学到。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(size, 3))
    y = np.where(x[:, 0] > 0.0, 0.05, -0.03) + rng.normal(scale=0.01, size=size)
    return x, y


def test_gbdt_beats_a_constant_on_a_step_function() -> None:
    x, y = _synthetic()
    fit = fit_gbdt(x, y, features=("a", "b", "c"), n_trees=60, depth=2)

    prediction = predict_gbdt(fit, x)
    total = float(((y - y.mean()) ** 2).sum())
    residual = float(((y - prediction) ** 2).sum())

    assert residual < 0.5 * total  # 学掉了至少一半方差
    assert prediction[x[:, 0] > 0.5].mean() > prediction[x[:, 0] < -0.5].mean()  # 方向对


def test_zero_weight_rows_do_not_move_the_fit() -> None:
    x, y = _synthetic()
    weights = np.ones(len(y))
    weights[::2] = 0.0  # 一半样本权重为 0

    polluted = y.copy()
    polluted[::2] = 99.0  # 把权重为 0 的行标签改成垃圾

    clean = fit_gbdt(x, y, features=("a", "b", "c"), sample_weight=weights, n_trees=30, depth=2)
    dirty = fit_gbdt(x, polluted, features=("a", "b", "c"), sample_weight=weights, n_trees=30, depth=2)

    # 权重为 0 的行在分裂统计、叶子取值、最小样本计数里都不该有影响
    assert np.allclose(predict_gbdt(clean, x), predict_gbdt(dirty, x))


def test_fit_is_deterministic_for_a_fixed_seed() -> None:
    x, y = _synthetic(size=1500)
    first = predict_gbdt(fit_gbdt(x, y, features=("a", "b", "c"), n_trees=20), x)
    second = predict_gbdt(fit_gbdt(x, y, features=("a", "b", "c"), n_trees=20), x)

    assert np.allclose(first, second)


def test_more_trees_reduce_training_error() -> None:
    x, y = _synthetic(size=2000)
    few = predict_gbdt(fit_gbdt(x, y, features=("a", "b", "c"), n_trees=5), x)
    many = predict_gbdt(fit_gbdt(x, y, features=("a", "b", "c"), n_trees=60), x)

    assert ((y - many) ** 2).sum() < ((y - few) ** 2).sum()


def test_tree_routes_rows_by_threshold() -> None:
    x, y = _synthetic(size=2000)
    fit = fit_gbdt(x, y, features=("a", "b", "c"), n_trees=1, depth=1)
    tree = fit.trees[0]

    # 单棵深度 1 的树：根有分裂，两个孩子的输出不同
    assert tree.feature[0] != -1
    left_value = tree.value[tree.left[0]]
    right_value = tree.value[tree.right[0]]
    assert left_value != right_value
    routed_left = x[:, tree.feature[0]] <= tree.threshold[0]
    assert predict_tree(tree, x)[routed_left].mean() == pytest.approx(left_value)


def test_length_mismatch_raises() -> None:
    x, y = _synthetic(size=100)

    with pytest.raises(ValueError, match="样本数不符"):
        fit_gbdt(x, y[:-1], features=("a", "b", "c"))
    with pytest.raises(ValueError, match="特征列数不符"):
        fit_gbdt(x, y, features=("a", "b"))
    with pytest.raises(ValueError, match="样本权重长度不符"):
        fit_gbdt(x, y, features=("a", "b", "c"), sample_weight=np.ones(3))


def test_negative_weights_raise() -> None:
    x, y = _synthetic(size=100)
    weights = np.ones(len(y))
    weights[0] = -1.0

    with pytest.raises(ValueError, match="样本权重须非负"):
        fit_gbdt(x, y, features=("a", "b", "c"), sample_weight=weights)


def test_depth_and_min_samples_are_validated() -> None:
    x, y = _synthetic(size=100)

    with pytest.raises(ValueError, match="深度至少 1"):
        fit_gbdt(x, y, features=("a", "b", "c"), depth=0)
    with pytest.raises(ValueError, match="学习率须在"):
        fit_gbdt(x, y, features=("a", "b", "c"), rate=0.0)
    assert DEFAULT_MIN_SAMPLES >= 2
