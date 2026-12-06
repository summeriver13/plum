"""回测副本生成脚本的退市标记测试：PIT 语义 + 退市终点不被丢成 no_data。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from plum.engine.backtest.analysis.execution import STATUS_DELISTED, fill_returns
from scripts.build_plum_market_from_qdata import (
    _check_symbol,
    build_symbol_frame,
    delisted_terminal_days,
    pit_delisted,
)

DATES = ["2021-08-30", "2021-08-31", "2021-09-01"]


def _lake_group(
    symbol: str = "600068.SH", dates: list[str] | None = None, flag: bool = True
) -> pd.DataFrame:
    """伪造湖里 clean/daily 的一段：退市股的 is_delisted 是整列 True。"""
    stamps = dates or DATES
    prices = [9.0, 9.5, 9.93, 10.0, 10.2][: len(stamps)]
    return pd.DataFrame(
        {
            "symbol": symbol,
            "datetime": pd.to_datetime(stamps),
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": 1e6,
            "amount": 1e7,
            "turn": 1.0,
            "turn_calc": 1.0,
            "pre_close": prices,
            "adj_factor": 1.0,
            "is_st": False,
            "is_delisted": flag,
            "limit_rate": 0.1,
            "limit_reason": None,
        }
    )

def test_pit_delisted_marks_terminal_and_later() -> None:
    stamps = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]))

    flags = pit_delisted(stamps, pd.Timestamp("2024-01-04"))

    assert flags.tolist() == [False, False, True, True]


def test_pit_delisted_is_all_false_for_active_symbol() -> None:
    assert pit_delisted(pd.Series(pd.to_datetime(DATES)), None).tolist() == [False, False, False]


def test_delisted_terminal_days_uses_lake_last_bar() -> None:
    bars = pd.concat(
        [
            _lake_group("600068.SH", ["2021-08-30", "2021-09-01"], flag=True),
            _lake_group("000001.SZ", ["2021-08-30", "2021-09-01"], flag=False),
        ],
        ignore_index=True,
    )

    terminal = delisted_terminal_days(bars)

    assert list(terminal) == ["600068.SH"]
    assert terminal["600068.SH"] == pd.Timestamp("2021-09-01")


def test_delisted_terminal_days_returns_empty_without_bars() -> None:
    assert delisted_terminal_days(pd.DataFrame({"symbol": [], "datetime": []})) == {}


def test_build_symbol_frame_marks_only_last_bar() -> None:
    frame = build_symbol_frame(
        "600068.SH", _lake_group(), None, None, pd.Timestamp("2021-09-01")
    )

    assert [bool(value) for value in frame["is_delisted"]] == [False, False, True]


def test_build_symbol_frame_leaves_active_symbol_unflagged() -> None:
    frame = build_symbol_frame(
        "000001.SZ", _lake_group("000001.SZ", flag=False), None, None, None
    )

    assert [bool(value) for value in frame["is_delisted"]] == [False, False, False]


def test_build_symbol_frame_does_not_mark_truncated_window() -> None:
    # 窗口在退市末日前就结束：截断不是退市，一根都不标
    group = _lake_group(dates=["2021-08-30", "2021-08-31"])

    frame = build_symbol_frame("600068.SH", group, None, None, pd.Timestamp("2021-09-01"))

    assert [bool(value) for value in frame["is_delisted"]] == [False, False]


def test_delisted_end_settles_at_last_close_instead_of_no_data() -> None:
    # 跨末日的退市样本必须走末收盘结算，不能落成 no_data 被静默丢掉
    frame = build_symbol_frame(
        "600068.SH", _lake_group(), None, None, pd.Timestamp("2021-09-01")
    )

    fills = fill_returns(
        "600068.SH", frame, pd.DatetimeIndex([frame.index[0]]), horizon=10
    )

    row = fills.iloc[0]
    assert row["status"] == STATUS_DELISTED
    assert row["ret"] == pytest.approx(9.93 / 9.5 - 1.0)


def test_check_symbol_rejects_whole_history_flag(tmp_path: Path) -> None:
    path = tmp_path / "600068.parquet"
    pd.DataFrame({"is_delisted": [True, True, True]}).to_parquet(path)

    problems = _check_symbol(path, _lake_group(), None)

    assert any("退市标记" in problem for problem in problems)


def test_check_symbol_accepts_pit_flag(tmp_path: Path) -> None:
    path = tmp_path / "600068.parquet"
    pd.DataFrame({"is_delisted": [False, False, True]}).to_parquet(path)

    assert _check_symbol(path, _lake_group(), None) == []
