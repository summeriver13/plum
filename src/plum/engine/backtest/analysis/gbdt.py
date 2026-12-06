"""梯度提升树（自实现，只用 numpy）：与岭回归做非线性对照。

为什么不装 sklearn / lightgbm：依赖清单里没有，为一次对照实验加一个重依赖不划算；而且这个
模型的复杂度必须可控——样本外期数有限，树越深越容易把噪音当信号。

实现要点（都用得上，不是玩具）：
- 直方图分裂：每个特征先按分位切 BIN_COUNT 个桶，找分裂点变成桶级累计求和；
- 支持**样本权重**（标签重叠的唯一性权重），节点值取 Σw·r / Σw；
- 行采样 0.8 + 特征采样 sqrt(p)，固定随机种子保证可复现；
- 叶子最小样本 200、深度默认 3：宁可欠拟合，也不要在这点样本上过拟合。

不做的：缺失值专用分支（面板 dropna 后没有缺失）、类别特征、单调约束。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from plum.engine.backtest.analysis.rank_model import FloatArray, RidgeFit, ridge_predict

BIN_COUNT = 32
DEFAULT_TREES = 100
DEFAULT_DEPTH = 3
DEFAULT_RATE = 0.05
DEFAULT_MIN_SAMPLES = 200
ROW_SAMPLE = 0.8
LEAF = -1


@dataclass(frozen=True)
class Tree:
    """一棵回归树，扁平数组存节点。"""

    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray


@dataclass(frozen=True)
class BoostedFit:
    """提升树拟合结果。"""

    features: tuple[str, ...]
    base: float
    rate: float
    trees: list[Tree] = field(default_factory=list)


def fit_gbdt(
    x: np.ndarray,
    y: np.ndarray,
    *,
    features: tuple[str, ...],
    sample_weight: np.ndarray | None = None,
    n_trees: int = DEFAULT_TREES,
    depth: int = DEFAULT_DEPTH,
    rate: float = DEFAULT_RATE,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    seed: int = 7,
) -> BoostedFit:
    """按平方损失做加法提升。"""
    matrix = np.asarray(x, dtype="float64")
    target = np.asarray(y, dtype="float64")
    if matrix.ndim != 2 or matrix.shape[1] != len(features):
        raise ValueError(f"特征列数不符：{matrix.shape} vs {len(features)}")
    if matrix.shape[0] != target.size:
        raise ValueError(f"样本数不符：{matrix.shape[0]} vs {target.size}")
    if not 0.0 < rate <= 1.0:
        raise ValueError(f"学习率须在 (0, 1]：{rate}")
    if depth < 1 or min_samples < 2:
        raise ValueError("深度至少 1、叶子最小样本至少 2")
    weights = np.ones(target.size) if sample_weight is None else np.asarray(sample_weight, dtype="float64")
    if weights.size != target.size:
        raise ValueError(f"样本权重长度不符：{weights.size} vs {target.size}")
    if not np.all(weights >= 0.0) or float(weights.sum()) <= 0.0:
        raise ValueError("样本权重须非负且总和为正")
    base = float(np.average(target, weights=weights))
    thresholds = _bin_edges(matrix, weights)
    prediction = np.full(target.size, base)
    rng = np.random.default_rng(seed)
    trees: list[Tree] = []
    for _ in range(n_trees):
        residual = target - prediction
        rows = _subsample(target.size, rng)
        tree = _build_tree(matrix, residual, weights, rows, thresholds, depth, min_samples, rng)
        prediction += rate * predict_tree(tree, matrix)
        trees.append(tree)
    return BoostedFit(features=features, base=base, rate=rate, trees=trees)


def predict_tree(tree: Tree, matrix: np.ndarray) -> np.ndarray:
    """按树走：从根开始，逐层按阈值分流。"""
    rows = np.arange(matrix.shape[0])
    node = np.zeros(matrix.shape[0], dtype="int64")
    active = tree.feature[node] != LEAF
    while bool(active.any()):
        current = node[active]
        values = matrix[rows[active], tree.feature[current]]
        go_left = values <= tree.threshold[current]
        node[active] = np.where(go_left, tree.left[current], tree.right[current])
        active = tree.feature[node] != LEAF
    return tree.value[node]


def predict_any(fit: RidgeFit | BoostedFit, x: Any) -> FloatArray:
    """按拟合结果类型自动选预测器：脚本里两条模型路径共用一行。"""
    if isinstance(fit, BoostedFit):
        return predict_gbdt(fit, x)
    return ridge_predict(fit, x)


def predict_gbdt(fit: BoostedFit, x: np.ndarray) -> np.ndarray:
    """累加所有树的输出。"""
    matrix = np.asarray(x, dtype="float64")
    if matrix.ndim != 2 or matrix.shape[1] != len(fit.features):
        raise ValueError(f"特征列数不符：{matrix.shape} vs {len(fit.features)}")
    prediction = np.full(matrix.shape[0], fit.base)
    for tree in fit.trees:
        prediction += fit.rate * predict_tree(tree, matrix)
    return prediction


def _bin_edges(matrix: np.ndarray, weights: np.ndarray) -> list[np.ndarray]:
    """每个特征的分位切点（加权），用来把连续值压成桶。"""
    edges: list[np.ndarray] = []
    quantiles = np.linspace(0.0, 1.0, BIN_COUNT + 1)[1:-1]
    for column in range(matrix.shape[1]):
        values = matrix[:, column]
        order = np.argsort(values)
        sorted_values = values[order]
        sorted_weights = weights[order]
        cumulative = np.cumsum(sorted_weights)
        if cumulative[-1] <= 0.0:
            edges.append(np.array([], dtype="float64"))
            continue
        share = cumulative / cumulative[-1]
        picks = np.searchsorted(share, quantiles)
        edges.append(np.unique(sorted_values[np.clip(picks, 0, values.size - 1)]))
    return edges


def _subsample(size: int, rng: np.random.Generator) -> np.ndarray:
    """行采样 + 特征采样（返回布尔掩码，形状是行数）。"""
    keep = rng.random(size) < ROW_SAMPLE
    if keep.sum() < 2:
        keep[:] = True
    return keep


def _build_tree(
    matrix: np.ndarray,
    residual: np.ndarray,
    weights: np.ndarray,
    rows: np.ndarray,
    thresholds: list[np.ndarray],
    depth: int,
    min_samples: int,
    rng: np.random.Generator,
) -> Tree:
    """建一棵树：递归找最大增益分裂，直到深度或样本数不够。"""
    feature: list[int] = []
    threshold: list[float] = []
    left: list[int] = []
    right: list[int] = []
    value: list[float] = []

    def new_node() -> int:
        feature.append(LEAF)
        threshold.append(0.0)
        left.append(-1)
        right.append(-1)
        value.append(0.0)
        return len(value) - 1

    def grow(index: int, node_rows: np.ndarray, level: int) -> None:
        w = weights[node_rows]
        r = residual[node_rows]
        total = float(w.sum())
        leaf = float((w * r).sum() / total) if total > 0.0 else 0.0
        value[index] = leaf
        if level >= depth or node_rows.size < 2 * min_samples:
            return
        best = _best_split(matrix, r, w, node_rows, thresholds, min_samples, rng)
        if best is None:
            return
        chosen, cut, gain = best
        if gain <= 0.0:
            return
        feature[index] = chosen
        threshold[index] = cut
        left_index, right_index = new_node(), new_node()
        left[index], right[index] = left_index, right_index
        go_left = matrix[node_rows, chosen] <= cut
        grow(left_index, node_rows[go_left], level + 1)
        grow(right_index, node_rows[~go_left], level + 1)

    grow(new_node(), np.flatnonzero(rows), 0)
    return Tree(
        feature=np.array(feature, dtype="int64"),
        threshold=np.array(threshold, dtype="float64"),
        left=np.array(left, dtype="int64"),
        right=np.array(right, dtype="int64"),
        value=np.array(value, dtype="float64"),
    )


def _best_split(
    matrix: np.ndarray,
    residual: np.ndarray,
    weights: np.ndarray,
    rows: np.ndarray,
    thresholds: list[np.ndarray],
    min_samples: int,
    rng: np.random.Generator,
) -> tuple[int, float, float] | None:
    """在桶级累计和上找平方损失增益最大的分裂（父节点增益减去左右子节点增益）。"""
    total_weight = float(weights.sum())
    total_sum = float((weights * residual).sum())
    parent = total_sum * total_sum / total_weight if total_weight > 0.0 else 0.0
    count = matrix.shape[1]
    candidates = max(1, int(np.sqrt(count)))
    picked = rng.choice(count, size=candidates, replace=False) if candidates < count else np.arange(count)
    best: tuple[int, float, float] | None = None
    values = matrix[rows]
    for column in picked:
        edges = thresholds[int(column)]
        if edges.size == 0:
            continue
        bins = np.searchsorted(edges, values[:, int(column)], side="left")
        size = edges.size + 1
        weight_sum = np.bincount(bins, weights=weights, minlength=size)
        residual_sum = np.bincount(bins, weights=weights * residual, minlength=size)
        # 叶子最小样本只数「权重为正」的行：权重 0 的样本在所有环节都不该有影响
        count_sum = np.bincount(bins, weights=(weights > 0.0).astype("float64"), minlength=size)
        left_weight = np.cumsum(weight_sum)[:-1]
        left_residual = np.cumsum(residual_sum)[:-1]
        left_count = np.cumsum(count_sum)[:-1]
        right_weight = total_weight - left_weight
        right_residual = total_sum - left_residual
        right_count = rows.size - left_count
        valid = (left_count >= min_samples) & (right_count >= min_samples) & (left_weight > 0.0) & (right_weight > 0.0)
        if not bool(valid.any()):
            continue
        gains = np.where(
            valid,
            left_residual**2 / np.where(left_weight > 0.0, left_weight, 1.0)
            + right_residual**2 / np.where(right_weight > 0.0, right_weight, 1.0)
            - parent,
            -np.inf,
        )
        position = int(np.argmax(gains))
        if best is None or float(gains[position]) > best[2]:
            best = (int(column), float(edges[position]), float(gains[position]))
    return best
