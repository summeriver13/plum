"""可执行成交：次日开盘买入，买不进就跳过，卖出遇跌停顺延。

标签层按收盘价成交，那只说明「信号成立」；买不到就一分钱赚不到，所以研究链路要再走一遍
执行口径。本模块把 (事件日, 标的) 摊成成交记录：

1. **入场取次日开盘**（entry_lag=1）：事件日收盘后才知道信号，最早只能次日开盘成交。
2. **买不进就跳过**：次日开盘涨停（用 pre_close 与 limit_rate 判，容差同标签层）或停牌
   无成交，记 buy_blocked，收益留空。不做「等开板再追」——那要么改成限价单模型，要么等于
   事后挑样本，两者都比跳过更难证伪。
3. **卖出**：持满 horizon 根 bar 的开盘卖出；遇跌停或停牌顺延到能卖的第一天，顺延超过
   max_defer 根就按当日收盘强制平仓（defer_days 记顺延天数，便于事后看顺延是否集中）。
4. **退市**：持有期内数据结束且标的退市，按该标的最末后复权收盘价结算；只有显式残值为 0
   或结算价缺失时才按 -100% 核销，同一标的只核销一次。不是退市则记 no_data 丢弃。
   退市标记按时点语义使用：出场窗口没有越过该标的最后有效交易日时不生效。

价格一律后复权（open × adj_factor），否则持有期内的分红送转会被当成亏损；涨跌停判定用
交易所口径的原始 pre_close/limit_rate，不受复权影响。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_HORIZON = 21
DEFAULT_ENTRY_LAG = 1
MAX_DEFER_DAYS = 10
# 与 labeling.LIMIT_TOLERANCE 一致：复权与舍入误差之内的相对差仍算涨跌停
LIMIT_TOLERANCE = 0.002
# 退市全损值：只有显式残值为 0 或结算价缺失时才写（与 labeling 同一口径）
DELIST_WRITE_OFF = -1.0

STATUS_FILLED = "filled"
STATUS_BUY_BLOCKED = "buy_blocked"
STATUS_DELISTED = "delisted"
STATUS_NO_DATA = "no_data"

FILL_COLUMNS = ("symbol", "t0", "entry_date", "exit_date", "ret", "status", "defer_days")

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
BoolArray = np.ndarray[Any, np.dtype[np.bool_]]
IntArray = np.ndarray[Any, np.dtype[np.intp]]


@dataclass(frozen=True)
class _Book:
    """单只标的的复权价与可买可卖标记（内部用）。"""

    stamps: pd.DatetimeIndex
    adj_open: FloatArray
    adj_close: FloatArray
    buyable: BoolArray
    sellable: BoolArray
    delisted: bool


def fill_returns(
    symbol: str,
    bars: pd.DataFrame,
    events: pd.DatetimeIndex | None = None,
    horizon: int = DEFAULT_HORIZON,
    *,
    entry_lag: int = DEFAULT_ENTRY_LAG,
    max_defer: int = MAX_DEFER_DAYS,
    delisted: bool | None = None,
    delisted_on: pd.Timestamp | str | None = None,
    residual_value: float | None = None,
) -> pd.DataFrame:
    """把事件日摊成成交记录。买不进的行保留（status=buy_blocked）供统计跳过率。

    delisted_on 给退市生效日（登记表口径），residual_value 给每股残余价值比例（0 即全损）；
    两者都给时 residual_value 优先。
    """
    if horizon < 1:
        raise ValueError(f"持有期至少 1 根 bar，收到 {horizon}")
    if entry_lag < 1:
        raise ValueError(f"入场至少滞后 1 根 bar，收到 {entry_lag}")
    if max_defer < 0:
        raise ValueError(f"顺延上限不能为负，收到 {max_defer}")
    book = _prepare(bars, delisted, delisted_on)
    wanted = pd.DatetimeIndex(pd.to_datetime(events)) if events is not None else book.stamps
    if wanted.size == 0:
        return pd.DataFrame(columns=list(FILL_COLUMNS))
    after = _first_after(book.stamps, wanted)
    entry_pos = after + (entry_lag - 1)
    inside = entry_pos < book.adj_open.size
    table = _assemble(
        symbol, book, entry_pos[inside], wanted[inside], horizon, max_defer, residual_value
    )
    return table.loc[table["status"] != STATUS_NO_DATA].reset_index(drop=True)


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
    # 时点列取第一次变 True 的那天；整列全 True（湖里现状）落到首根，等价于「样本内已退市」
    return pd.Timestamp(frame.index[int(np.argmax(flags))])


def _delisted_end(
    frame: pd.DataFrame, delisted: bool | None, delisted_on: pd.Timestamp | str | None
) -> bool:
    """退市结算只在样本真的走到末日时生效：全历史 True 的标记不污染末日前的正常持有期。"""
    cutoff = _delisted_cutoff(frame, delisted, delisted_on)
    return cutoff is not None and pd.Timestamp(frame.index[-1]) >= cutoff


def _prepare(
    bars: pd.DataFrame, delisted: bool | None, delisted_on: pd.Timestamp | str | None = None
) -> _Book:
    """排序、复权、标出可买可卖。涨跌停用原始价判，收益用复权价算。"""
    _require(bars, ("open", "close", "pre_close", "limit_rate", "volume", "adj_factor"))
    if bars.empty:
        raise ValueError("bars 为空")
    frame = bars.sort_index()
    factor = frame["adj_factor"].to_numpy(dtype="float64")
    open_ = frame["open"].to_numpy(dtype="float64")
    close = frame["close"].to_numpy(dtype="float64")
    pre_close = frame["pre_close"].to_numpy(dtype="float64")
    limit = frame["limit_rate"].to_numpy(dtype="float64")
    traded = frame["volume"].to_numpy(dtype="float64") > 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        change = open_ / pre_close - 1.0
        buyable = traded & np.isfinite(change) & (change < limit - LIMIT_TOLERANCE)
        sellable = traded & np.isfinite(change) & (change > -(limit - LIMIT_TOLERANCE))
    return _Book(
        stamps=pd.DatetimeIndex(frame.index),
        adj_open=open_ * factor,
        adj_close=close * factor,
        buyable=buyable,
        sellable=sellable,
        delisted=_delisted_end(frame, delisted, delisted_on),
    )


def _first_after(stamps: pd.DatetimeIndex, events: pd.DatetimeIndex) -> IntArray:
    """事件日之后紧接的第一根 bar；事件落在非交易日也取之后第一根，不跳过。"""
    return np.searchsorted(
        stamps.to_numpy(), events.to_numpy(), side="right"
    ).astype(np.intp)


def _window(
    values: FloatArray | BoolArray, positions: IntArray, width: int
) -> tuple[Any, BoolArray]:
    """从 positions 起连续 width 根的取值矩阵与有效位掩码（越界位为假）。"""
    index = positions[:, None] + np.arange(width)[None, :]
    valid = index < values.size
    inside = np.clip(index, 0, max(values.size - 1, 0))
    return np.where(valid, values[inside], 0), valid


def settlement_returns(price: float, entry: FloatArray, residual: float | None) -> FloatArray:
    """退市结算收益：显式残值优先，其次最后成交价，价格缺失才判全损。"""
    if residual is not None:
        return np.full(entry.size, float(residual) - 1.0)
    if np.isfinite(price) and price > 0.0:
        return price / entry - 1.0
    return np.full(entry.size, DELIST_WRITE_OFF)


def _assemble(
    symbol: str,
    book: _Book,
    entry_pos: IntArray,
    event_stamps: pd.DatetimeIndex,
    horizon: int,
    max_defer: int,
    residual_value: float | None = None,
) -> pd.DataFrame:
    """逐事件定成交价与状态：买不进优先，数据不够再分退市与样本边界。"""
    entry_price = book.adj_open[entry_pos]
    target = entry_pos + horizon
    window, valid = _window(book.sellable, target, max_defer + 1)
    sold = (window & valid).astype(bool)
    has_sell = sold.any(axis=1)
    first = np.argmax(sold, axis=1).astype(np.intp)
    last = book.adj_close.size - 1
    force = target + max_defer
    filled_open = has_sell
    filled_close = ~has_sell & (force <= last)
    at_end = ~has_sell & ~filled_close
    status = np.full(entry_pos.size, STATUS_FILLED, dtype=object)
    ret = np.full(entry_pos.size, np.nan, dtype="float64")
    exit_pos = np.clip(target, 0, last)
    defer = np.zeros(entry_pos.size, dtype=np.intp)
    exit_pos[filled_open] = (target + first)[filled_open]
    ret[filled_open] = book.adj_open[exit_pos[filled_open]] / entry_price[filled_open] - 1.0
    defer[filled_open] = first[filled_open]
    exit_pos[filled_close] = force[filled_close]
    ret[filled_close] = book.adj_close[exit_pos[filled_close]] / entry_price[filled_close] - 1.0
    defer[filled_close] = max_defer
    exit_pos[at_end] = last
    status[at_end] = STATUS_DELISTED if book.delisted else STATUS_NO_DATA
    ends = at_end & book.delisted
    last_close = float(book.adj_close[last]) if book.adj_close.size else float("nan")
    ret[ends] = settlement_returns(last_close, entry_price[ends], residual_value)
    write_off = ends & (ret == DELIST_WRITE_OFF)
    if int(write_off.sum()) > 1:
        # 同一标的只核销一次：重复的退市窗口退回按最后成交价结算
        keep = int(np.flatnonzero(write_off)[int(np.argmin(entry_pos[write_off]))])
        repeat = write_off.copy()
        repeat[keep] = False
        ret[repeat] = settlement_returns(last_close, entry_price[repeat], None)
        status[repeat & ~np.isfinite(ret)] = STATUS_NO_DATA
    blocked = ~book.buyable[entry_pos]
    status[blocked] = STATUS_BUY_BLOCKED
    ret[blocked] = np.nan
    exit_pos[blocked] = entry_pos[blocked]
    exit_date = book.stamps[exit_pos].to_numpy().copy()
    exit_date[blocked] = np.datetime64("NaT")
    return pd.DataFrame(
        {
            "symbol": symbol,
            "t0": event_stamps,
            "entry_date": book.stamps[entry_pos],
            "exit_date": exit_date,
            "ret": ret,
            "status": status,
            "defer_days": defer,
        }
    )
