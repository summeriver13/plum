"""结构突变检验的口径测试：分组读数、Welch t、变点 Bonferroni、状态无前视。"""

from __future__ import annotations

import pandas as pd
import pytest

from plum.engine.backtest.analysis.regime import (
    break_test,
    group_stat,
    monthly_returns,
    regime_table,
    rolling_annual,
    trailing_state,
    welch_t,
    yearly_table,
)


def _series(values: list[float], start: str = "2022-01-31") -> pd.Series:
    index = pd.date_range(start, periods=len(values), freq="ME")
    return pd.Series(values, index=index, dtype="float64")


def test_monthly_returns_are_simple_pct_changes() -> None:
    equity = pd.Series([1.0, 1.1, 1.21], index=pd.date_range("2022-01-31", periods=3, freq="ME"))
    assert monthly_returns(equity).tolist() == pytest.approx([0.1, 0.1])


def test_group_stat_reads_mean_median_win_rate() -> None:
    stat = group_stat("x", _series([0.1, -0.05, 0.02, 0.03]))

    assert stat.periods == 4
    assert stat.mean == pytest.approx(0.025)
    assert stat.median == pytest.approx(0.025)
    assert stat.win_rate == pytest.approx(0.75)
    assert stat.total == pytest.approx(1.1 * 0.95 * 1.02 * 1.03 - 1.0)


def test_welch_t_is_zero_for_identical_segments() -> None:
    same = _series([0.02, -0.01, 0.03, 0.01])
    assert welch_t(same, same) == pytest.approx(0.0)


def test_welch_t_flags_a_mean_shift() -> None:
    left = _series([0.05, 0.04, 0.06, 0.05, 0.045, 0.055])
    right = _series([-0.05, -0.04, -0.06, -0.05, -0.045, -0.055])
    assert welch_t(left, right) > 10.0


def test_regime_table_splits_by_state_and_reports_t() -> None:
    returns = _series([0.05, 0.06, 0.04, 0.05, 0.055, 0.045, 0.05, 0.06] + [-0.02, -0.03, -0.01, -0.02, -0.025, -0.015, -0.02, -0.03])
    state = pd.Series([True] * 8 + [False] * 8, index=returns.index)

    table = regime_table(returns, state)

    assert table["状态"].tolist() == ["上行", "下行"]
    assert table.loc[0, "期数"] == 8 and table.loc[1, "期数"] == 8
    means = table["月均"].to_numpy(dtype="float64")
    assert means[0] > 0.0 > means[1]
    assert table.loc[0, "胜率"] == 1.0 and table.loc[1, "胜率"] == 0.0
    assert table.attrs["welch_t"] > 10.0  # 两组几乎不重叠


def test_trailing_state_does_not_use_future_data() -> None:
    market = pd.Series([0.01] * 6 + [-0.10] + [0.01] * 6, index=pd.date_range("2022-01-31", periods=13, freq="ME"))

    state = trailing_state(market, window=6)

    # 第 7 期（索引 6）的大跌只能影响它自己之后的状态，前面 6 期的状态仍由前 6 期构成
    assert bool(state.iloc[5]) is True
    assert bool(state.iloc[6]) is False  # 窗口里含那次大跌，和转负


def test_yearly_table_groups_by_calendar_year() -> None:
    returns = _series([0.02] * 12 + [0.01] * 12, start="2022-01-31")

    table = yearly_table(returns)

    assert table["年份"].tolist() == ["2022", "2023"]
    assert table.loc[0, "月均"] == pytest.approx(0.02)


def test_break_test_bonferroni_threshold_grows_with_candidates() -> None:
    short = _series([0.02, -0.01] * 12)  # 24 期，min_side=12 → 1 个候选
    long = _series([0.02, -0.01] * 48)  # 96 期 → 73 个候选

    assert break_test(long)["candidates"] > break_test(short)["candidates"]
    assert break_test(long)["threshold"] > break_test(short)["threshold"]  # 候选越多门槛越高


def test_break_test_finds_a_planted_shift() -> None:
    values = [0.04, 0.03, 0.05, 0.04, 0.045, 0.035] * 4 + [-0.03, -0.04, -0.02, -0.035, -0.045, -0.03] * 4
    found = break_test(_series(values), min_side=12)

    assert found["split"] == pytest.approx(24.0)
    assert found["t"] > 10.0  # welch_t(前, 后) 的符号是「前减后」
    assert found["before_mean"] > 0.0 > found["after_mean"]


def test_break_test_needs_enough_periods() -> None:
    with pytest.raises(ValueError, match="做不了变点检验"):
        break_test(_series([0.01] * 5), min_side=12)


def test_rolling_annual_compounds_the_window() -> None:
    flat = _series([0.01] * 24)
    result = rolling_annual(flat, window=12)

    assert result.iloc[:11].isna().all()
    assert result.iloc[-1] == pytest.approx(1.01**12 - 1.0)
