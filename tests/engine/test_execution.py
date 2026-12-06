"""执行口径测试：次日开盘成交、买不进跳过、卖出顺延、退市按末根收盘价结算。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.execution import (
    DELIST_WRITE_OFF,
    STATUS_BUY_BLOCKED,
    STATUS_DELISTED,
    STATUS_FILLED,
    fill_returns,
)

DAYS = pd.DatetimeIndex(pd.date_range("2024-01-01", periods=10, freq="B"))
LIMIT_RATE = 0.1


def _bars(
    rows: list[tuple[float, float]],
    *,
    adj: list[float] | None = None,
    volume: list[float] | None = None,
    pre_close: list[float] | None = None,
    delisted: bool = False,
) -> pd.DataFrame:
    """按 (open, close) 序列造日线。pre_close 默认取上一根收盘；除权日照交易所口径单独给。"""
    open_ = np.array([row[0] for row in rows], dtype="float64")
    close = np.array([row[1] for row in rows], dtype="float64")
    previous = np.concatenate(([close[0]], close[:-1]))
    basis = previous if pre_close is None else np.array(pre_close, dtype="float64")
    factor = np.ones(len(rows)) if adj is None else np.array(adj, dtype="float64")
    traded = np.full(len(rows), 1000.0) if volume is None else np.array(volume, dtype="float64")
    return pd.DataFrame(
        {
            "open": open_,
            "close": close,
            "pre_close": basis,
            "limit_rate": LIMIT_RATE,
            "volume": traded,
            "adj_factor": factor,
            "is_delisted": delisted,
        },
        index=DAYS[: len(rows)],
    )


def test_buys_next_open_and_sells_official_open() -> None:
    frame = _bars([(10.0, 10.0), (10.5, 11.0), (11.2, 11.5), (11.4, 12.0)])
    fills = fill_returns("000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=2)
    row = fills.iloc[0]
    assert row["status"] == STATUS_FILLED
    assert row["entry_date"] == DAYS[1]  # 次日开盘，不是事件日收盘
    assert row["exit_date"] == DAYS[3]
    assert row["ret"] == pytest.approx(11.4 / 10.5 - 1.0)
    assert row["defer_days"] == 0


def test_limit_up_open_cannot_be_bought() -> None:
    frame = _bars([(10.0, 10.0), (11.0, 11.0), (11.0, 11.5)])
    fills = fill_returns("000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=1)
    row = fills.iloc[0]
    assert row["status"] == STATUS_BUY_BLOCKED
    assert np.isnan(row["ret"])
    assert pd.isna(row["exit_date"])


def test_suspended_entry_is_skipped() -> None:
    frame = _bars([(10.0, 10.0), (10.0, 10.0), (10.5, 10.6)], volume=[1000.0, 0.0, 1000.0])
    fills = fill_returns("000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=1)
    assert fills.iloc[0]["status"] == STATUS_BUY_BLOCKED


def test_sell_defers_when_limit_down() -> None:
    frame = _bars([(10.0, 10.0), (10.0, 10.0), (10.0, 10.0), (9.0, 9.2), (9.3, 9.5)])
    fills = fill_returns("000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=2)
    row = fills.iloc[0]
    assert row["exit_date"] == DAYS[4]  # 第 3 天跌停卖不掉，顺延一天
    assert row["defer_days"] == 1
    assert row["ret"] == pytest.approx(9.3 / 10.0 - 1.0)


def test_force_close_after_max_defer() -> None:
    # 连续跌停：每天都比前收低 10%，顺延到上限仍卖不掉
    rows = [(10.0, 10.0), (10.0, 10.0), (10.0, 10.0), (9.0, 9.0), (8.1, 8.1), (7.29, 7.29)]
    fills = fill_returns(
        "000001.SZ", _bars(rows), pd.DatetimeIndex([DAYS[0]]), horizon=2, max_defer=2
    )
    row = fills.iloc[0]
    assert row["defer_days"] == 2
    assert row["exit_date"] == DAYS[5]
    assert row["ret"] == pytest.approx(7.29 / 10.0 - 1.0)  # 强平按当日收盘


def test_delisting_settles_at_last_close() -> None:
    # 吸收合并/换股：末日收盘 12 元，不能按 -100% 核销
    frame = _bars([(10.0, 10.0), (10.0, 10.0), (10.0, 12.0)], delisted=True)
    fills = fill_returns("000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=5)
    row = fills.iloc[0]
    assert row["status"] == STATUS_DELISTED
    assert row["ret"] == pytest.approx(12.0 / 10.0 - 1.0)
    assert row["exit_date"] == DAYS[2]


def test_zero_residual_is_written_off() -> None:
    frame = _bars([(10.0, 10.0), (10.0, 10.0), (10.0, 12.0)], delisted=True)
    fills = fill_returns(
        "000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=5, residual_value=0.0
    )
    assert fills.iloc[0]["ret"] == DELIST_WRITE_OFF


def test_write_off_happens_at_most_once_per_symbol() -> None:
    frame = _bars([(10.0, 10.0), (10.0, 10.0), (10.0, 12.0)], delisted=True)
    events = pd.DatetimeIndex([DAYS[0], DAYS[1]])
    fills = fill_returns("000001.SZ", frame, events, horizon=5, residual_value=0.0)
    assert len(fills) == 2
    assert fills["ret"].tolist()[0] == DELIST_WRITE_OFF
    assert fills["ret"].tolist()[1] == pytest.approx(12.0 / 10.0 - 1.0)


def test_delisted_whole_history_flag_does_not_touch_normal_windows() -> None:
    # 湖里的 is_delisted 是整列 True，正常持有期（有真实出场 bar）不能被它污染
    frame = _bars([(10.0, 10.0), (10.0, 11.0), (11.0, 12.0)], delisted=True)
    fills = fill_returns("000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=1)
    row = fills.iloc[0]
    assert row["status"] == STATUS_FILLED
    assert row["ret"] == pytest.approx(11.0 / 10.0 - 1.0)


def test_truncated_slice_before_delisting_is_dropped() -> None:
    # 截断的样本不是退市：delisted_on 晚于末根 bar 时不结算，照旧记 no_data 丢弃
    frame = _bars([(10.0, 10.0), (10.0, 10.0)], delisted=True)
    fills = fill_returns(
        "000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=5, delisted_on="2024-06-01"
    )
    assert fills.empty


def test_live_symbol_running_out_of_data_is_dropped() -> None:
    frame = _bars([(10.0, 10.0), (10.0, 10.0), (10.0, 10.0)])
    fills = fill_returns("000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=5)
    assert fills.empty


def test_returns_use_adjusted_prices() -> None:
    # 除权日：原始价 10 → 8，但交易所公布的 pre_close 也是 8，所以不算跌停
    frame = _bars(
        [(10.0, 10.0), (10.0, 10.0), (10.0, 10.0), (8.0, 8.0)],
        adj=[1.0, 1.0, 1.0, 1.25],
        pre_close=[10.0, 10.0, 10.0, 8.0],
    )
    fills = fill_returns("000001.SZ", frame, pd.DatetimeIndex([DAYS[0]]), horizon=2)
    assert fills.iloc[0]["ret"] == pytest.approx(0.0)  # 除权缺口不算亏损


def test_event_on_weekend_enters_next_trading_day() -> None:
    frame = _bars([(10.0, 10.0)] * 8)
    saturday = pd.DatetimeIndex([pd.Timestamp("2024-01-06")])
    fills = fill_returns("000001.SZ", frame, saturday, horizon=1)
    assert fills.iloc[0]["entry_date"] == DAYS[5]  # 周六的下一个交易日


def test_every_bar_is_labelled_when_events_is_none() -> None:
    frame = _bars([(10.0, 10.0)] * 5)
    fills = fill_returns("000001.SZ", frame, horizon=1)
    assert len(fills) == 3  # 末两根没有「次日开盘 + 持满 1 根」的完整窗口
    assert fills.iloc[0]["entry_date"] == DAYS[1]


def test_rejects_bad_arguments() -> None:
    frame = _bars([(10.0, 10.0)] * 3)
    with pytest.raises(ValueError, match="持有期至少"):
        fill_returns("000001.SZ", frame, horizon=0)
    with pytest.raises(ValueError, match="入场至少滞后"):
        fill_returns("000001.SZ", frame, entry_lag=0)
    with pytest.raises(ValueError, match="缺少列"):
        fill_returns("000001.SZ", frame.drop(columns=["pre_close"]))
    with pytest.raises(ValueError, match="is_delisted"):
        fill_returns("000001.SZ", frame.drop(columns=["is_delisted"]))

