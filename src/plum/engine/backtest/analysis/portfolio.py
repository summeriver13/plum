"""组合层权重：等权 / 逆波动 / HRP。

三个方案都在同一套选股上比较，只换「同一批股票怎么分配资金」。权重只用截至决策日的
价格（过去 window 个交易日的日收益），不做前瞻。

为什么不做完整风险平价（需要解二次规划）与协方差收缩：样本外期数有限，权重方案之间
的差异远小于选股与成本；先把「有没有用」这件事测出来，参数化到需要 scipy 的程度不值得。

HRP（López de Prado ch.16）= 平均连接聚类 + 递归二分，复杂度 O(n^3)：上千只票的横截面
跑不动，也不符合小资金的持仓数，所以超过 ``HRP_MAX_NAMES`` 直接报错，请配 ``--top-n``。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCHEMES: tuple[str, ...] = ("equal", "inverse_vol", "hrp")
DEFAULT_WINDOW = 60
MIN_OBSERVATIONS = 40
HRP_MAX_NAMES = 150
DATE_COLUMN = "datetime"
SYMBOL_COLUMN = "symbol"
WEIGHT_COLUMN = "weight"


def daily_returns(bars: pd.DataFrame) -> pd.DataFrame:
    """宽表日收益：行是交易日、列是标的，用后复权价。"""
    frame = bars.loc[:, [DATE_COLUMN, SYMBOL_COLUMN, "close", "adj_factor"]].copy()
    frame["adj_close"] = frame["close"].astype("float64") * frame["adj_factor"].astype("float64")
    wide = frame.pivot_table(index=DATE_COLUMN, columns=SYMBOL_COLUMN, values="adj_close")
    return pd.DataFrame(wide).sort_index().pct_change()


def trailing_cov(returns: pd.DataFrame, day: pd.Timestamp, symbols: list[str], window: int) -> np.ndarray:
    """截至 ``day``（含）的 window 个交易日、给定标的的协方差矩阵（年化不影响相对权重）。"""
    history = returns.loc[returns.index <= pd.Timestamp(day)]
    available = [name for name in symbols if name in history.columns]
    part = history.loc[:, available].tail(window).dropna(axis=1, how="any")
    if part.shape[1] < 2 or part.shape[0] < MIN_OBSERVATIONS:
        return np.zeros((0, 0))
    matrix = np.cov(part.to_numpy(dtype="float64"), rowvar=False)
    return np.atleast_2d(matrix)


def inverse_vol_weights(cov: np.ndarray) -> np.ndarray:
    """逆波动权重：1/σ 归一化。对角协方差下等价于只按风险贡献分钱。"""
    diagonal = np.diag(cov)
    if diagonal.size < 1 or not np.all(diagonal > 0.0):
        raise ValueError("协方差对角线非正，算不出逆波动权重")
    inverse = 1.0 / np.sqrt(diagonal)
    return inverse / inverse.sum()


def hrp_weights(cov: np.ndarray) -> np.ndarray:
    """HRP：先按相关距离聚类拿到叶序，再自顶向下按簇方差二分。"""
    size = int(cov.shape[0])
    if size < 2:
        return np.ones(max(size, 0))
    if size > HRP_MAX_NAMES:
        raise ValueError(f"HRP 只支持 ≤{HRP_MAX_NAMES} 只（当前 {size}），请用 --top-n 限定持仓数")
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    distance = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    order = _leaf_order(distance)
    weights = np.ones(size)
    _bisect(cov, order, weights)
    return weights / weights.sum()


def _leaf_order(distance: np.ndarray) -> list[int]:
    """平均连接层次聚类，返回叶序（簇距离取成员两两距离的平均）。"""
    size = distance.shape[0]
    clusters: dict[int, list[int]] = {index: [index] for index in range(size)}
    merge: list[tuple[int, int]] = []
    members = dict(clusters)
    current = dict(clusters)
    next_id = size
    while len(current) > 1:
        ids = sorted(current)
        best: tuple[float, int, int] | None = None
        for position, left in enumerate(ids):
            for right in ids[position + 1 :]:
                block = distance[np.ix_(members[left], members[right])]
                value = float(block.mean())
                if best is None or value < best[0]:
                    best = (value, left, right)
        if best is None:
            break
        _, left, right = best
        merged = members[left] + members[right]
        current.pop(left)
        current.pop(right)
        members[next_id] = merged
        current[next_id] = merged
        merge.append((left, right))
        next_id += 1
    return members[max(current)]


def _bisect(cov: np.ndarray, order: list[int], weights: np.ndarray) -> None:
    """递归二分：按两簇的逆方差组合方差分配，均分到叶子。"""
    if len(order) < 2:
        return
    split = len(order) // 2
    left, right = order[:split], order[split:]
    left_var = _cluster_variance(cov, left)
    right_var = _cluster_variance(cov, right)
    total = left_var + right_var
    alpha = 1.0 if total <= 0.0 else 1.0 - left_var / total
    weights[left] *= alpha
    weights[right] *= 1.0 - alpha
    _bisect(cov, left, weights)
    _bisect(cov, right, weights)


def _cluster_variance(cov: np.ndarray, members: list[int]) -> float:
    """簇内逆方差组合的方差（HRP 原文的 cluster var）。"""
    block = cov[np.ix_(members, members)]
    diagonal = np.diag(block)
    if not np.all(diagonal > 0.0):
        return float(np.trace(block))
    inverse = 1.0 / diagonal
    weights = inverse / inverse.sum()
    return float(weights @ block @ weights)


def attach_weights(
    frame: pd.DataFrame,
    bars: pd.DataFrame,
    scheme: str,
    window: int = DEFAULT_WINDOW,
    *,
    quantile: float = 1.0,
    count: int | None = None,
) -> pd.DataFrame:
    """给**每期入选**的标的一列 ``weight``（未入选填 1.0，反正不会被选中用）。

    只对入选者算协方差：上千只的横截面做 HRP 是 O(n^3)，未持仓的票也不该参与资金分配。
    入选口径必须与 ``portfolio_returns`` 一致（同一预测列、同一 count）。
    """
    if scheme not in SCHEMES:
        raise ValueError(f"权重方案只能是 {list(SCHEMES)}：{scheme}")
    result = frame.copy()
    result[WEIGHT_COLUMN] = 1.0
    if scheme == "equal":
        return result
    returns = daily_returns(bars)
    for day, index in frame.groupby(DATE_COLUMN, sort=True).groups.items():
        rows = frame.loc[index]
        size = max(1, int(np.ceil(len(rows) * quantile))) if count is None else min(count, len(rows))
        chosen = rows.nlargest(size, "prediction")
        picked = chosen.index
        symbols = [str(name) for name in chosen[SYMBOL_COLUMN]]
        stamp = pd.Timestamp(str(day))
        history = returns.loc[returns.index <= stamp]
        usable = [
            name for name in symbols
            if name in history.columns and history[name].tail(window).notna().all()
        ]
        if len(usable) < 2:
            values = np.full(len(symbols), 1.0 / max(len(symbols), 1))
        else:
            cov = trailing_cov(returns, stamp, usable, window)
            raw = inverse_vol_weights(cov) if scheme == "inverse_vol" else hrp_weights(cov)
            mapping = dict(zip(usable, raw, strict=True))
            fallback = float(np.mean(raw))  # 历史不足的标的按均值补，避免凭空 0 权重
            weights = np.array([mapping.get(name, fallback) for name in symbols])
            values = weights / weights.sum()
        result.loc[picked, WEIGHT_COLUMN] = values
    return result
