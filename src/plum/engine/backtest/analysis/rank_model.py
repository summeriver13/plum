"""截面排序模型：加权岭回归 + 截面 IC + 分位组合。

为什么是截面而不是时序：A 股同一时点的收益差异远大于同一标的的时序差异，模型该按日横着比
（每天的样本互相比，预测当天谁跑赢），而不是预测单只票的时间序列。

口径：

- **拟合**：加权最小二乘 + L2 惩罚，解 ``(XᵀWX + αI)w = XᵀWy``；截距不惩罚（先按样本权重
  中心化，再把截距反解回原始尺度）。权重用 ``sample_weights`` 的平均唯一性。
- **IC**：每日截面的 Spearman 秩相关，再对有效日取平均。不能对全样本算——不同日期的收益
  水平不可比，混在一起算出来的是「哪天行情好」而不是「模型排得准不准」。
- **组合**：每日取预测最高的 ``quantile`` 份额等权买入，收益为这些标的的均值；换手率按前后
  两期持仓的对称差算（``|Δ持仓| / 2 / 持仓数``），首期建仓记 1。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FloatArray = np.ndarray[Any, np.dtype[np.float64]]

MIN_IC_SAMPLES = 10
DEFAULT_QUANTILE = 0.2
MIN_SAMPLES = 2
TRIM_FRACTION = 0.05
AGGREGATES = ("mean", "median", "trimmed")
REQUIRED_COLUMNS = ("datetime", "symbol", "prediction", "forward")
DEFAULT_SMOOTH = 3
DEFAULT_BUFFER = (0.15, 0.25)


@dataclass(frozen=True)
class RidgeFit:
    """拟合结果：特征权重、截距、特征顺序。"""

    weights: FloatArray
    intercept: float
    features: tuple[str, ...] = ()


def fit_ridge(
    x: Any,
    y: Any,
    sample_weight: Any = None,
    alpha: float = 1.0,
    features: tuple[str, ...] = (),
) -> RidgeFit:
    """截面加权岭回归闭式解。含 NaN 的样本先剔除，剔完不足 2 行报错。"""
    if alpha <= 0.0:
        raise ValueError(f"岭回归正则必须为正：{alpha}")
    matrix = np.asarray(x, dtype="float64")
    target = np.asarray(y, dtype="float64")
    if matrix.ndim != 2:
        raise ValueError(f"特征矩阵须为二维：{matrix.shape}")
    if matrix.shape[0] != target.size:
        raise ValueError(f"特征与标签行数不一致：{matrix.shape[0]} vs {target.size}")
    weights = np.ones(target.size, dtype="float64") if sample_weight is None else np.asarray(
        sample_weight, dtype="float64"
    )
    if weights.size != target.size:
        raise ValueError(f"样本权重行数不一致：{weights.size} vs {target.size}")
    if (weights < 0.0).any():
        raise ValueError("样本权重不能为负")
    keep = np.isfinite(target) & np.isfinite(weights) & (weights > 0.0)
    keep &= np.isfinite(matrix).all(axis=1)
    matrix, target, weights = matrix[keep], target[keep], weights[keep]
    if target.size < MIN_SAMPLES:
        raise ValueError(f"有效样本不足 {MIN_SAMPLES} 行：{target.size}")
    total = weights.sum()
    x_mean = (matrix * weights[:, None]).sum(axis=0) / total
    y_mean = float((target * weights).sum() / total)
    centered = matrix - x_mean
    scaled = centered.T * weights
    gram = scaled @ centered + alpha * np.eye(matrix.shape[1])
    fitted = np.linalg.solve(gram, scaled @ (target - y_mean))
    return RidgeFit(
        weights=fitted,
        intercept=float(y_mean - x_mean @ fitted),
        features=tuple(features),
    )


def ridge_predict(fit: RidgeFit, x: Any) -> FloatArray:
    """按拟合出的权重与截距预测。不做 NaN 填补，缺值样本由调用方决定去留。"""
    matrix = np.asarray(x, dtype="float64")
    if matrix.ndim != 2 or matrix.shape[1] != fit.weights.size:
        raise ValueError(f"特征列数不符：{matrix.shape} vs {fit.weights.size}")
    return matrix @ fit.weights + fit.intercept


def rank_ic(frame: pd.DataFrame) -> float:
    """每日截面秩相关的平均。列：datetime / symbol / prediction / forward。"""
    clean = _clean_frame(frame)
    scores: list[float] = []
    for _, part in clean.groupby("datetime", sort=True):
        if len(part) < MIN_IC_SAMPLES:
            continue
        value = part["prediction"].rank().corr(part["forward"].rank())
        if np.isfinite(value):
            scores.append(float(value))
    if not scores:
        raise ValueError(f"没有足够的截面样本算 IC（每日至少 {MIN_IC_SAMPLES} 只）")
    return float(np.mean(scores))


def portfolio_returns(
    frame: pd.DataFrame,
    column: str = "prediction",
    quantile: float = DEFAULT_QUANTILE,
    *,
    smallest: bool = False,
    count: int | None = None,
    weight: str | None = None,
    buffer: tuple[float, float] | None = None,
) -> tuple[pd.Series, pd.Series]:
    """每期按某列取一边分位持有，返回 (逐期收益, 逐期单边换手率)。

    默认等权；给 ``weight`` 列名则按该列加权（每期归一到 1），换手率改为
    ``0.5 × Σ|Δw|``（权重口径，等权时与对称差口径一致）。收益用持仓的真实加权均值。
    两条腿各自有持仓就各自有换手，成本必须逐腿扣——多空价差只扣一次成本会低估一半。
    给 ``buffer=(进, 出)`` 换成缓冲带选股（老持仓没跌出「出」分位就不换），换手口径不变。
    """
    _validate(quantile)
    if column not in frame.columns:
        raise ValueError(f"缺少列：{column}")
    columns = ["datetime", "symbol", column, "forward"]
    if weight is not None:
        if weight not in frame.columns:
            raise ValueError(f"缺少列：{weight}")
        columns.append(weight)
    clean = _clean_frame(frame, tuple(columns))
    returns: dict[pd.Timestamp, float] = {}
    turnovers: dict[pd.Timestamp, float] = {}
    previous: dict[str, float] = {}
    for day, part in clean.groupby("datetime", sort=True):
        if buffer is None:
            held = _pick(part, column, quantile, smallest, count)
        else:
            held = _pick_buffered(part, column, quantile, smallest, count, tuple(previous), buffer)
        stamp = pd.Timestamp(str(day))
        if weight is None:
            returns[stamp] = float(held["forward"].mean())
            shares = dict.fromkeys((str(name) for name in held["symbol"]), 1.0 / max(len(held), 1))
        else:
            raw = held[weight].astype("float64")
            shares = {str(name): float(value) for name, value in zip(held["symbol"], raw / raw.sum(), strict=True)}
            returns[stamp] = float((held["forward"].astype("float64") * raw / raw.sum()).sum())
        if not previous:
            turnovers[stamp] = 1.0
        else:
            names = set(shares) | set(previous)
            moved = sum(abs(shares.get(name, 0.0) - previous.get(name, 0.0)) for name in names)
            turnovers[stamp] = moved / 2.0
        previous = shares
    return pd.Series(returns, name="gross"), pd.Series(turnovers, name="turnover")

def net_returns(
    frame: pd.DataFrame,
    column: str = "prediction",
    quantile: float = DEFAULT_QUANTILE,
    *,
    smallest: bool = False,
    cost_bp: float = 0.0,
    count: int | None = None,
) -> pd.Series:
    """每期前分位（或前 count 只）的净收益：毛收益减该腿换手成本（换手按一边算）。"""
    gross, turnover = portfolio_returns(frame, column, quantile, smallest=smallest, count=count)
    return (gross - turnover * cost_bp / 1e4).rename("net")


def top_quantile_returns(
    frame: pd.DataFrame,
    quantile: float = DEFAULT_QUANTILE,
    *,
    count: int | None = None,
    weight: str | None = None,
    buffer: tuple[float, float] | None = None,
) -> tuple[pd.Series, pd.Series]:
    """多头腿：每日取预测最高的分位份额（或前 count 只），默认等权。"""
    return portfolio_returns(frame, quantile=quantile, count=count, weight=weight, buffer=buffer)


def quintile_returns(
    frame: pd.DataFrame,
    column: str = "prediction",
    *,
    n: int = 5,
    cost_bp: float = 0.0,
) -> pd.DataFrame:
    """五分位拆解：Q1 = 该列最高的一档，Qn = 最低的一档，每档等权、逐档扣自己的换手成本。

    分档按当期排名位置等分（``floor(位置 × n / 截面数)``），不是按数值切——预测值分布
    逐期变形，按数值切会让档位大小漂移。成本逐档算：各档进出名单不同，换手也不同，
    合起来扣一次会低估——多空价差只扣一次成本就是这种错。
    """
    if n < 2:
        raise ValueError(f"分位档数至少 2：{n}")
    if column not in frame.columns:
        raise ValueError(f"缺少列：{column}")
    clean = _clean_frame(frame, ("datetime", "symbol", column, "forward"))
    curves: dict[str, dict[pd.Timestamp, float]] = {f"Q{index}": {} for index in range(1, n + 1)}
    previous: dict[str, dict[str, float]] = {}
    for day, part in clean.groupby("datetime", sort=True):
        ordered = part.sort_values(column, ascending=False)
        size = len(ordered)
        bucket = np.floor(np.arange(size, dtype="float64") * n / size).astype("int64")
        stamp = pd.Timestamp(str(day))
        for index in range(n):
            chosen = ordered.iloc[np.flatnonzero(bucket == index)]
            if chosen.empty:
                continue
            key = f"Q{index + 1}"
            shares = dict.fromkeys((str(name) for name in chosen["symbol"]), 1.0 / len(chosen))
            was = previous.get(key)
            if was is None:
                turnover = 1.0
            else:
                names = set(shares) | set(was)
                turnover = sum(abs(shares.get(x, 0.0) - was.get(x, 0.0)) for x in names) / 2.0
            gross = float(chosen["forward"].mean())
            curves[key][stamp] = gross - turnover * cost_bp / 1e4
            previous[key] = shares
    return pd.DataFrame(curves)


def buffered_picks(
    frame: pd.DataFrame,
    column: str = "prediction",
    *,
    count: int,
    held: tuple[str, ...] = (),
    buffer: tuple[float, float] = DEFAULT_BUFFER,
) -> list[str]:
    """按缓冲带选出 count 只（回测与纸面账本共用同一套「老持仓留着、新名字过门槛」口径）。"""
    ordered = frame.sort_values(column, ascending=False).reset_index(drop=True)
    picked = _pick_buffered(ordered, column, 1.0, False, count, held, buffer)
    return [str(name) for name in picked["symbol"]]


def parse_buffer(text: str) -> tuple[float, float]:
    """把命令行写的「进,出」解析成缓冲带，分数的合法性交给 ``_pick_buffered`` 校验。"""
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"缓冲带要写成 进,出：{text}")
    return float(parts[0]), float(parts[1])


def smooth_predictions(frame: pd.DataFrame, window: int = DEFAULT_SMOOTH) -> pd.DataFrame:
    """按标的对预测做 trailing 均值：换手控制的第一招，只压噪声不动排序口径。

    ``min_periods=1`` 让每只票的第一期沿用原值；只用当期与过去期，不引入未来信息。
    回归目标与 IC 一律还在原始预测上算，被平滑的只是拿去选股的列。
    """
    if window < 1:
        raise ValueError(f"平滑期数至少 1：{window}")
    if "prediction" not in frame.columns:
        raise ValueError("缺少列：prediction")
    ordered = frame.sort_values(["symbol", "datetime"])
    rolled = ordered.groupby("symbol", sort=False)["prediction"].transform(
        lambda values: values.rolling(window, min_periods=1).mean()
    )
    return ordered.assign(prediction=rolled)


def selection_returns(
    frame: pd.DataFrame,
    column: str = "prediction",
    quantile: float = DEFAULT_QUANTILE,
    *,
    smallest: bool = False,
    aggregate: str = "mean",
    count: int | None = None,
) -> pd.Series:
    """每期按某列取一边分位等权，返回逐期收益（不扣成本）。

    aggregate 支持 mean / median / trimmed。必须同时看：A 股等权组合的收益分布右尾极重，
    均值口径的年化会被几只连续涨停的票拉高，中位数与截尾均值才反映「典型持仓」的体验。
    """
    _validate(quantile)
    if aggregate not in AGGREGATES:
        raise ValueError(f"未知聚合方式：{aggregate}")
    if column not in frame.columns:
        raise ValueError(f"缺少列：{column}")
    clean = _clean_frame(frame, ("datetime", "symbol", column, "forward"))
    picks = [
        _pick(part, column, quantile, smallest, count)
        for _, part in clean.groupby("datetime", sort=True)
    ]
    chosen = pd.concat(picks, ignore_index=True)
    grouped = chosen.groupby("datetime", sort=True)["forward"]
    if aggregate == "median":
        return grouped.median()
    if aggregate == "trimmed":
        return grouped.apply(_trimmed_mean)
    return grouped.mean()




def top_quantile_rows(
    frame: pd.DataFrame,
    column: str = "prediction",
    quantile: float = DEFAULT_QUANTILE,
    *,
    smallest: bool = False,
    count: int | None = None,
) -> pd.DataFrame:
    """每期取一边分位（或前 count 只）的行——等权组合的成分股，保留其余列与索引。"""
    _validate(quantile)
    if column not in frame.columns:
        raise ValueError(f"缺少列：{column}")
    usable = frame.dropna(subset=[column, "forward"])
    if usable.empty:
        raise ValueError("没有有效样本：prediction 或 forward 全为空")
    keep = [
        _pick(part, column, quantile, smallest, count).index.to_numpy()
        for _, part in usable.groupby("datetime", sort=True)
    ]
    return frame.loc[np.concatenate(keep)]


def _validate(quantile: float) -> None:
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"分位必须严格在 0~1 之间：{quantile}")


def _pick(
    part: pd.DataFrame,
    column: str,
    quantile: float,
    smallest: bool,
    count: int | None = None,
) -> pd.DataFrame:
    """一边分位的行；给了 count 就按绝对只数取（小资金只能持几十只时用）。"""
    if count is None:
        size = max(1, int(np.ceil(len(part) * quantile)))
    else:
        if count < 1:
            raise ValueError(f"持仓数至少 1 只：{count}")
        size = min(count, len(part))
    return part.nsmallest(size, column) if smallest else part.nlargest(size, column)


def _pick_buffered(
    part: pd.DataFrame,
    column: str,
    quantile: float,
    smallest: bool,
    count: int | None,
    held: tuple[str, ...],
    buffer: tuple[float, float],
) -> pd.DataFrame:
    """带缓冲带的一边分位：老持仓没跌出「出」分位就留着，新名字要进「进」分位才买。

    先留老持仓（超过 size 时按预测砍最差的），再拿新名字补空位，最后从榜上补满——否则
    现金仓位会随噪声漂移，而缓冲带该省的是边界抖动带来的换手，不是仓位。名次按当期预测
    位置算（0 最好），与 ``_pick`` 同一口径。
    """
    entry, exit_ = buffer
    if not 0.0 < entry <= exit_ <= 1.0:
        raise ValueError(f"缓冲带须满足 0 < 进 ≤ 出 ≤ 1：{buffer}")
    if count is None:
        size = max(1, int(np.ceil(len(part) * quantile)))
    else:
        if count < 1:
            raise ValueError(f"持仓数至少 1 只：{count}")
        size = min(count, len(part))
    ordered = part.sort_values(column, ascending=smallest).reset_index(drop=True)
    position = np.arange(len(ordered), dtype="float64") / max(len(ordered), 1)
    names = np.array([str(name) for name in ordered["symbol"]], dtype=object)
    was_held = np.isin(names, list(held))
    picked = np.flatnonzero(was_held & (position <= exit_))[:size]
    if picked.size < size:
        fresh = np.flatnonzero(~was_held & (position <= entry))
        picked = np.concatenate([picked, fresh[: size - picked.size]])
    if picked.size < size:
        rest = np.setdiff1d(np.arange(len(ordered)), picked)
        picked = np.concatenate([picked, rest[: size - picked.size]])
    return ordered.iloc[np.sort(picked)]


def _trimmed_mean(values: pd.Series) -> float:
    """双侧各去掉 5% 的均值：把连续涨停这类极端样本压掉，再看典型收益。"""
    ordered = values.sort_values()
    cut = int(len(ordered) * TRIM_FRACTION)
    kept = ordered.iloc[cut : len(ordered) - cut] if cut else ordered
    return float(kept.mean()) if len(kept) else float(ordered.mean())


def _clean_frame(
    frame: pd.DataFrame, columns: tuple[str, ...] = REQUIRED_COLUMNS
) -> pd.DataFrame:
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"缺少列：{missing}")
    clean = frame[list(columns)].dropna()
    if clean.empty:
        raise ValueError("没有有效样本：prediction 或 forward 全为空")
    return clean
