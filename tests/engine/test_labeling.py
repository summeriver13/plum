"""三重障碍与固定持有期标签的口径测试。

这些断言就是标签层的合同：后复权、σ 不看未来、同根 bar 双触记止损、退市结算、
买不进的样本剔除。改实现前先想清楚为什么这些值是这样。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.labeling import (
    DELIST_WRITE_OFF,
    BarrierSpec,
    daily_sigma,
    fixed_horizon,
    tradable_entries,
    triple_barrier,
)

INDEX = pd.bdate_range("2024-01-01", periods=40)


def _bars(
    close: np.ndarray,
    *,
    factor: np.ndarray | None = None,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    is_delisted: bool = False,
) -> pd.DataFrame:
    """造日线：默认 high=low=close、平量、无涨跌停、无退市。"""
    close = np.asarray(close, dtype="float64")
    size = close.size
    frame = pd.DataFrame(
        {
            "close": close,
            "high": close if high is None else high,
            "low": close if low is None else low,
            "volume": np.full(size, 1_000.0) if volume is None else volume,
            "pre_close": np.concatenate(([close[0]], close[:-1])),
            "limit_rate": np.full(size, 0.1),
            "adj_factor": np.ones(size) if factor is None else factor,
            "is_delisted": is_delisted,
        },
        index=INDEX[:size],
    )
    return frame


def _wobble(size: int, step: float = 0.004, start: float = 10.0) -> np.ndarray:
    """交替 ±step 的价格路径：σ 稳定在 step 附近，方便把障碍放到 5σ 以外。"""
    returns = np.tile([step, -step], size // 2 + 1)[: size - 1]
    return start * np.cumprod(np.concatenate(([1.0], 1.0 + returns)))


def test_daily_sigma_ignores_future_bars() -> None:
    close = pd.Series(_wobble(40), index=INDEX)
    before = daily_sigma(close, span=20)
    noisy = close.copy()
    noisy.iloc[30:] *= 3.0
    after = daily_sigma(noisy, span=20)

    assert before.iloc[:30].equals(after.iloc[:30])
    assert before.iloc[:20].isna().all()


def test_profit_barrier_hits_the_expected_bar() -> None:
    close = _wobble(40)
    entry = 30
    close[entry + 3] = close[entry] * 1.03
    bars = _bars(close)

    labels = triple_barrier("600519.SH", bars, BarrierSpec(profit_mult=5, stop_mult=5))
    row = labels[labels["t0"] == INDEX[entry]].iloc[0]

    assert row["label"] == 1
    assert row["touched"] == "pt"
    assert row["held_bars"] == 3
    assert row["t1"] == INDEX[entry + 3]
    sigma = float(daily_sigma(pd.Series(close), span=20).iloc[entry])
    assert sigma == pytest.approx(0.004, rel=0.05)
    assert row["ret"] == pytest.approx(5 * sigma, rel=1e-6)


def test_stop_barrier_hits_the_expected_bar() -> None:
    close = _wobble(40)
    entry = 30
    close[entry + 2] = close[entry] * 0.95
    bars = _bars(close)

    labels = triple_barrier("600519.SH", bars, BarrierSpec(profit_mult=5, stop_mult=5))
    row = labels[labels["t0"] == INDEX[entry]].iloc[0]

    assert row["label"] == -1
    assert row["touched"] == "sl"
    assert row["held_bars"] == 2
    assert row["ret"] < 0


def test_same_bar_touching_both_sides_counts_as_stop() -> None:
    close = _wobble(40)
    entry = 30
    spike = np.full(40, close[entry])
    bars = _bars(close, high=spike * 1.03, low=spike * 0.95)

    labels = triple_barrier("600519.SH", bars, BarrierSpec(profit_mult=5, stop_mult=5))
    row = labels[labels["t0"] == INDEX[entry]].iloc[0]

    assert row["touched"] == "sl"
    assert row["label"] == -1


def test_vertical_barrier_exits_at_close() -> None:
    close = _wobble(40)
    entry = 30
    bars = _bars(close)

    labels = triple_barrier(
        "600519.SH", bars, BarrierSpec(horizon=5, profit_mult=5, stop_mult=5)
    )
    row = labels[labels["t0"] == INDEX[entry]].iloc[0]

    assert row["touched"] == "vb"
    assert row["label"] == 0
    assert row["held_bars"] == 5
    assert row["t1"] == INDEX[entry + 5]
    assert row["ret"] == pytest.approx(close[entry + 5] / close[entry] - 1.0)


def test_delisted_symbol_settles_at_last_close() -> None:
    close = _wobble(40)
    bars = _bars(close[:35], is_delisted=True)

    labels = triple_barrier(
        "600519.SH", bars, BarrierSpec(horizon=10), events=pd.DatetimeIndex([INDEX[30]])
    )

    row = labels.iloc[0]
    assert row["touched"] == "delisted"
    assert row["ret"] == pytest.approx(close[34] / close[30] - 1.0)
    assert row["label"] == int(np.sign(np.round(close[34] / close[30] - 1.0, 12)))
    assert row["t1"] == INDEX[34]
    assert row["held_bars"] == 4


def test_zero_residual_label_is_written_off() -> None:
    close = _wobble(40)
    bars = _bars(close[:35], is_delisted=True)

    labels = triple_barrier(
        "600519.SH",
        bars,
        BarrierSpec(horizon=10),
        events=pd.DatetimeIndex([INDEX[30]]),
        residual_value=0.0,
    )

    assert labels.iloc[0]["ret"] == DELIST_WRITE_OFF
    assert labels.iloc[0]["label"] == -1


def test_write_off_happens_at_most_once_per_symbol() -> None:
    close = _wobble(40)
    bars = _bars(close[:35], is_delisted=True)

    labels = fixed_horizon(
        "600519.SH",
        bars,
        horizon=10,
        events=pd.DatetimeIndex([INDEX[30], INDEX[33]]),
        residual_value=0.0,
    )

    assert labels["ret"].tolist()[0] == DELIST_WRITE_OFF
    assert labels["ret"].tolist()[1] == pytest.approx(close[34] / close[33] - 1.0)


def test_delisted_whole_history_flag_does_not_touch_normal_windows() -> None:
    # 整列 is_delisted=True 时，有真实出场 bar 的窗口照常算收益，不进退市结算
    close = _wobble(40)
    bars = _bars(close[:35], is_delisted=True)

    labels = fixed_horizon(
        "600519.SH", bars, horizon=5, events=pd.DatetimeIndex([INDEX[20]])
    )

    row = labels.iloc[0]
    assert row["touched"] == "vb"
    assert row["ret"] == pytest.approx(close[25] / close[20] - 1.0)
    assert row["t1"] == INDEX[25]


def test_truncated_slice_before_delisting_is_dropped() -> None:
    close = _wobble(40)
    bars = _bars(close[:35], is_delisted=True)

    labels = fixed_horizon(
        "600519.SH",
        bars,
        horizon=10,
        events=pd.DatetimeIndex([INDEX[30]]),
        delisted_on="2024-06-01",
    )

    assert labels.empty


def test_sample_edge_without_delisting_is_dropped() -> None:
    close = _wobble(40)
    bars = _bars(close[:35], is_delisted=False)

    labels = triple_barrier(
        "600519.SH",
        bars,
        BarrierSpec(horizon=10, profit_mult=5, stop_mult=5),
        events=pd.DatetimeIndex([INDEX[30]]),
    )

    assert labels.empty


def test_limit_up_entry_is_not_tradable() -> None:
    close = _wobble(40)
    close[30] = close[29] * 1.10
    bars = _bars(close)
    events = pd.DatetimeIndex([INDEX[30]])

    assert not bool(tradable_entries(bars).loc[INDEX[30]])
    assert triple_barrier("600519.SH", bars, events=events).empty
    kept = triple_barrier("600519.SH", bars, events=events, skip_untradable=False)
    assert len(kept) == 1


def test_suspended_entry_is_not_tradable() -> None:
    close = _wobble(40)
    volume = np.full(40, 1_000.0)
    volume[30] = 0.0
    bars = _bars(close, volume=volume)

    labels = triple_barrier(
        "600519.SH", bars, events=pd.DatetimeIndex([INDEX[30]])
    )

    assert labels.empty


def test_adjustment_keeps_dividend_gap_from_firing_stop() -> None:
    """未复权路径上有 -20% 除权缺口，后复权后应是横盘到期，不该记止损。"""
    adjusted = _wobble(40)
    factor = np.ones(40)
    factor[31:] = 1.25
    raw = adjusted / factor
    bars = _bars(raw, factor=factor, high=raw * 1.001, low=raw * 0.999)

    labels = triple_barrier(
        "600519.SH",
        bars,
        BarrierSpec(horizon=5, profit_mult=5, stop_mult=5),
        events=pd.DatetimeIndex([INDEX[30]]),
    )

    row = labels.iloc[0]
    assert row["touched"] == "vb"
    assert row["ret"] == pytest.approx(adjusted[35] / adjusted[30] - 1.0)
    assert row["ret"] > -0.01


def test_fixed_horizon_reports_sign_and_return() -> None:
    close = _wobble(40)
    bars = _bars(close)

    labels = fixed_horizon(
        "600519.SH", bars, 3, events=pd.DatetimeIndex([INDEX[30], INDEX[31]])
    )

    first = labels[labels["t0"] == INDEX[30]].iloc[0]
    assert first["t1"] == INDEX[33]
    assert first["held_bars"] == 3
    assert first["touched"] == "vb"
    expected = close[33] / close[30] - 1.0
    assert first["ret"] == pytest.approx(expected)
    assert first["label"] == int(np.sign(expected))


def test_spec_validation() -> None:
    with pytest.raises(ValueError, match="持有期至少"):
        BarrierSpec(horizon=0)
    with pytest.raises(ValueError, match="障碍的倍数必须为正"):
        BarrierSpec(stop_mult=0.0)


def test_missing_columns_are_named() -> None:
    bars = _bars(_wobble(40)).drop(columns=["adj_factor"])
    with pytest.raises(ValueError, match="adj_factor"):
        triple_barrier("600519.SH", bars)


def test_delisting_flag_must_be_stated_when_absent() -> None:
    bars = _bars(_wobble(40)).drop(columns=["is_delisted"])
    with pytest.raises(ValueError, match="delisted"):
        triple_barrier("600519.SH", bars)
    assert len(triple_barrier("600519.SH", bars, delisted=False)) > 0
