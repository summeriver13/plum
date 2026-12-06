"""三重障碍与固定持有期标签 —— 金融机器学习的地基。

三重障碍（AFML 第 3 章）：以事件日收盘价为入场，上下各放一个按波动率缩放的障碍、
再放一个时间障碍，先碰到哪个记哪个——-1（止损）/ 0（到期横盘）/ +1（止盈）。
障碍随个股波动自适应。固定持有期则是入场后第 h 根 bar 收盘出场，给出收益本身，
供回归或排序任务使用。口径（都有对应测试，别改）：

1. **价格必须后复权**（close × adj_factor）：未复权价会把除权缺口当暴跌、止损假触发；
   模块内部自己乘，调用方传湖里的原始 OHLC + adj_factor。
2. **σ 只用事件日及之前的数据**：后复权收益的 20 日 EWMA 标准差，t0 当天收益已知
   （入场在收盘），所以对齐 t0、不 shift、不看 t1 之后。
3. **事件日买不进的样本剔除**：收盘涨停（抢不到）与无成交（停牌）都不能按收盘价成交。

边界情形一律保守：同根 bar 两侧都触及记止损；数据在垂直障碍前结束且标的是退市 →
按该标的最末后复权收盘价结算（只有显式残值为 0 或结算价缺失才记 -100%，同一标的只核销
一次），不是退市则丢弃该事件；触障收益取障碍价位 ±mult×σ，不模拟跳空穿越的滑点。
重叠标签的降权在 ``sample_weights``。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from plum.engine.backtest.analysis.execution import settlement_returns

DEFAULT_HORIZON = 10
DEFAULT_SIGMA_SPAN = 20
DEFAULT_PROFIT_MULT = 1.0
DEFAULT_STOP_MULT = 1.0
MIN_SIGMA_SPAN = 3
# 涨停判定容差：收盘价与理论涨停价的相对差在这之内就算涨停（复权/舍入误差）
LIMIT_TOLERANCE = 0.002
# 退市全损值：正常退市按末根收盘价结算，只有显式残值为 0 或结算价缺失才写这个值
DELIST_WRITE_OFF = -1.0

TOUCHED_PROFIT = "pt"
TOUCHED_STOP = "sl"
TOUCHED_VERTICAL = "vb"
TOUCHED_DELISTED = "delisted"
TOUCHED_NO_DATA = "no_data"

LABEL_COLUMNS = (
    "symbol",
    "t0",
    "t1",
    "ret",
    "label",
    "touched",
    "sigma",
    "held_bars",
)

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
BoolArray = np.ndarray[Any, np.dtype[np.bool_]]
IntArray = np.ndarray[Any, np.dtype[np.intp]]


@dataclass(frozen=True)
class BarrierSpec:
    """三重障碍参数：时间跨度、上下障碍的 σ 倍数、波动率跨度。"""

    horizon: int = DEFAULT_HORIZON
    profit_mult: float = DEFAULT_PROFIT_MULT
    stop_mult: float = DEFAULT_STOP_MULT
    sigma_span: int = DEFAULT_SIGMA_SPAN

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"持有期至少 1 根 bar，收到 {self.horizon}")
        if self.sigma_span < MIN_SIGMA_SPAN:
            raise ValueError(f"波动率跨度至少 {MIN_SIGMA_SPAN} 天，收到 {self.sigma_span}")
        if self.profit_mult <= 0 or self.stop_mult <= 0:
            raise ValueError("上下障碍的倍数必须为正")


@dataclass(frozen=True)
class _Bars:
    """单只标的的后复权价格与逐日 σ（内部用，不对外暴露）。"""

    stamps: pd.DatetimeIndex
    high: FloatArray
    low: FloatArray
    close: FloatArray
    sigma: FloatArray
    tradable: BoolArray
    delisted: bool


@dataclass(frozen=True)
class _Resolved:
    """逐事件的收益、标签、触及类型与出场位置。"""

    ret: FloatArray
    label: IntArray
    touched: np.ndarray[Any, np.dtype[np.str_]]
    exit_pos: IntArray
    held: IntArray


def daily_sigma(close: pd.Series, span: int = DEFAULT_SIGMA_SPAN) -> pd.Series:
    """日波动率：后复权收益的 EWMA 标准差，对齐到当日收盘，不含未来信息。"""
    if span < MIN_SIGMA_SPAN:
        raise ValueError(f"波动率跨度至少 {MIN_SIGMA_SPAN} 天，收到 {span}")
    returns = close.pct_change()
    return returns.ewm(span=span, min_periods=span).std()


def tradable_entries(bars: pd.DataFrame) -> pd.Series:
    """事件日能否按收盘价买入：收盘涨停（抢不到）与无成交（停牌）都算不能。"""
    _require(bars, ("close", "pre_close", "limit_rate", "volume"))
    at_limit = (bars["close"] / bars["pre_close"] - 1.0) >= (
        bars["limit_rate"] - LIMIT_TOLERANCE
    )
    return (bars["volume"] > 0) & ~at_limit


def triple_barrier(
    symbol: str,
    bars: pd.DataFrame,
    spec: BarrierSpec = BarrierSpec(),
    *,
    events: pd.DatetimeIndex | None = None,
    delisted: bool | None = None,
    skip_untradable: bool = True,
    delisted_on: pd.Timestamp | str | None = None,
    residual_value: float | None = None,
) -> pd.DataFrame:
    """按三重障碍给单只标的打标签，返回逐事件一行。

    bars 是湖里的原始日线（需 high/low/close/adj_factor，剔除不可买样本时还需
    pre_close/limit_rate/volume），events 为 None 时对每根可交易 bar 都打标签。
    delisted 为 None 时取 bars 的 is_delisted 末值，取不到就报错——退市不核销会把
    最坏的那批样本当成「样本边界」丢掉，是静默偏差，必须显式表态。
    """
    prepared = _prepare(bars, spec.sigma_span, skip_untradable, delisted, delisted_on)
    positions = _positions(prepared, events)
    if positions.size == 0:
        return pd.DataFrame(columns=list(LABEL_COLUMNS))
    entry = prepared.close[positions]
    sigma = prepared.sigma[positions]
    upper = entry * (1.0 + spec.profit_mult * sigma)
    lower = entry * (1.0 - spec.stop_mult * sigma)
    hit_up = _window(prepared.high, positions, spec.horizon) >= upper[:, None]
    hit_down = _window(prepared.low, positions, spec.horizon) <= lower[:, None]
    stop_first = hit_down.any(axis=1) & (
        ~hit_up.any(axis=1) | (np.argmax(hit_down, axis=1) <= np.argmax(hit_up, axis=1))
    )
    profit_first = hit_up.any(axis=1) & ~stop_first
    hit = stop_first | profit_first
    # 先触的那根 bar 决定出场：止盈取上障碍那根，止损取下障碍那根
    first_bar = np.where(stop_first, np.argmax(hit_down, axis=1), np.argmax(hit_up, axis=1))
    held = np.where(hit, first_bar + 1, spec.horizon)
    exit_pos = positions + held
    resolved = _Resolved(
        ret=np.where(
            stop_first,
            -spec.stop_mult * sigma,
            np.where(profit_first, spec.profit_mult * sigma, _close_at(prepared, exit_pos, entry)),
        ),
        label=np.where(stop_first, -1, np.where(profit_first, 1, 0)),
        touched=np.where(
            stop_first,
            TOUCHED_STOP,
            np.where(profit_first, TOUCHED_PROFIT, TOUCHED_VERTICAL),
        ).astype(object),
        exit_pos=exit_pos,
        held=held,
    )
    unresolved = ~hit & (exit_pos >= prepared.close.size)
    return _finish(symbol, prepared, positions, resolved, unresolved, residual_value)


def fixed_horizon(
    symbol: str,
    bars: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    *,
    events: pd.DatetimeIndex | None = None,
    delisted: bool | None = None,
    skip_untradable: bool = True,
    delisted_on: pd.Timestamp | str | None = None,
    residual_value: float | None = None,
) -> pd.DataFrame:
    """按固定持有期打标签：入场后第 horizon 根 bar 的收盘出场。"""
    if horizon < 1:
        raise ValueError(f"持有期至少 1 根 bar，收到 {horizon}")
    prepared = _prepare(bars, DEFAULT_SIGMA_SPAN, skip_untradable, delisted, delisted_on)
    positions = _positions(prepared, events)
    if positions.size == 0:
        return pd.DataFrame(columns=list(LABEL_COLUMNS))
    entry = prepared.close[positions]
    exit_pos = positions + horizon
    ret = _close_at(prepared, exit_pos, entry)
    resolved = _Resolved(
        ret=ret,
        label=np.sign(np.round(ret, 12)).astype(np.intp),
        touched=np.full(ret.size, TOUCHED_VERTICAL, dtype=object),
        exit_pos=exit_pos,
        held=np.full(ret.size, horizon, dtype=np.intp),
    )
    unresolved = exit_pos >= prepared.close.size
    return _finish(symbol, prepared, positions, resolved, unresolved, residual_value)


def _require(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"bars 缺少列：{missing}")


def _delisted_cutoff(
    frame: pd.DataFrame, delisted: bool | None, delisted_on: pd.Timestamp | str | None
) -> pd.Timestamp | None:
    """退市生效日；None 表示样本内没有退市。只用来判「窗口是否越过末日」，不看单根 bar。"""
    if delisted is False:
        return None
    if delisted_on is not None:
        return pd.Timestamp(delisted_on)
    if delisted is True:
        return pd.Timestamp(frame.index[-1])
    if "is_delisted" not in frame.columns:
        raise ValueError("bars 没有 is_delisted 列，必须显式传 delisted=True/False")
    flags = frame["is_delisted"].to_numpy(dtype=bool)
    if not flags[-1]:
        return None
    return pd.Timestamp(frame.index[int(np.argmax(flags))])


def _delisted_end(
    frame: pd.DataFrame, delisted: bool | None, delisted_on: pd.Timestamp | str | None
) -> bool:
    """退市结算只在样本真的走到末日时生效：全历史 True 的标记不污染末日前的正常持有期。"""
    cutoff = _delisted_cutoff(frame, delisted, delisted_on)
    return cutoff is not None and pd.Timestamp(frame.index[-1]) >= cutoff


def _prepare(
    bars: pd.DataFrame,
    sigma_span: int,
    skip_untradable: bool,
    delisted: bool | None,
    delisted_on: pd.Timestamp | str | None = None,
) -> _Bars:
    """排序、后复权、算 σ、标出可买事件——口径统一收在这里。"""
    _require(bars, ("high", "low", "close", "adj_factor"))
    if bars.empty:
        raise ValueError("bars 为空")
    frame = bars.sort_index()
    factor = frame["adj_factor"].to_numpy(dtype="float64")
    close = frame["close"].to_numpy(dtype="float64") * factor
    sigma = daily_sigma(pd.Series(close, index=frame.index), sigma_span)
    tradable = (
        tradable_entries(frame).to_numpy(dtype=bool)
        if skip_untradable
        else np.ones(close.size, dtype=bool)
    )
    return _Bars(
        stamps=pd.DatetimeIndex(frame.index),
        high=frame["high"].to_numpy(dtype="float64") * factor,
        low=frame["low"].to_numpy(dtype="float64") * factor,
        close=close,
        sigma=sigma.to_numpy(dtype="float64"),
        tradable=tradable,
        delisted=_delisted_end(frame, delisted, delisted_on),
    )


def _positions(prepared: _Bars, events: pd.DatetimeIndex | None) -> IntArray:
    """可打标签的事件位置：可买、σ 有值且为正，再按 events 过滤。"""
    usable = prepared.tradable & np.isfinite(prepared.sigma) & (prepared.sigma > 0)
    if events is not None:
        usable = usable & prepared.stamps.isin(pd.DatetimeIndex(events))
    return np.flatnonzero(usable).astype(np.intp)


def _window(values: FloatArray, positions: IntArray, width: int) -> FloatArray:
    """事件之后第 1..width 根 bar 的取值矩阵；越界填 NaN，比较时自然为假。"""
    index = positions[:, None] + 1 + np.arange(width)[None, :]
    valid = index < values.size
    return np.where(valid, values[np.clip(index, 0, values.size - 1)], np.nan)


def _close_at(prepared: _Bars, exit_pos: IntArray, entry: FloatArray) -> FloatArray:
    inside = np.clip(exit_pos, 0, prepared.close.size - 1)
    return prepared.close[inside] / entry - 1.0


def _finish(
    symbol: str,
    prepared: _Bars,
    positions: IntArray,
    resolved: _Resolved,
    unresolved: BoolArray,
    residual_value: float | None = None,
) -> pd.DataFrame:
    """补退市结算、丢掉没有结果的事件，组装成标签表。"""
    last = prepared.close.size - 1
    label = resolved.label.copy()
    ret = resolved.ret.copy()
    touched = resolved.touched.copy()
    exit_pos = resolved.exit_pos.copy()
    held = resolved.held.copy()
    if prepared.delisted:
        last_close = float(prepared.close[last]) if prepared.close.size else float("nan")
        exit_pos[unresolved] = last
        held[unresolved] = last - positions[unresolved]
        touched[unresolved] = TOUCHED_DELISTED
        ret[unresolved] = settlement_returns(
            last_close, prepared.close[positions[unresolved]], residual_value
        )
        label[unresolved] = np.sign(np.round(ret[unresolved], 12)).astype(np.intp)
        write_off = unresolved & (ret == DELIST_WRITE_OFF)
        if int(write_off.sum()) > 1:
            # 同一标的只核销一次：重复的退市窗口退回按最后成交价结算
            keep = int(np.flatnonzero(write_off)[int(np.argmin(positions[write_off]))])
            repeat = write_off.copy()
            repeat[keep] = False
            ret[repeat] = settlement_returns(last_close, prepared.close[positions[repeat]], None)
            label[repeat] = np.sign(np.round(ret[repeat], 12)).astype(np.intp)
            touched[repeat & ~np.isfinite(ret)] = TOUCHED_NO_DATA
    else:
        touched[unresolved] = TOUCHED_NO_DATA
    table = pd.DataFrame(
        {
            "symbol": symbol,
            "t0": prepared.stamps[positions],
            "t1": prepared.stamps[np.clip(exit_pos, 0, last)],
            "ret": ret,
            "label": label,
            "touched": touched,
            "sigma": prepared.sigma[positions],
            "held_bars": held,
        }
    )
    return table.loc[table["touched"] != TOUCHED_NO_DATA].reset_index(drop=True)

