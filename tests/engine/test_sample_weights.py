"""重叠标签的样本权重口径。"""

from __future__ import annotations

import pandas as pd
import pytest

from plum.engine.backtest.analysis.sample_weights import (
    add_uniqueness,
    average_uniqueness,
)

CALENDAR = pd.bdate_range("2024-01-01", periods=5)


def test_non_overlapping_labels_all_weigh_one() -> None:
    starts = ["2024-01-01", "2024-01-03", "2024-01-05"]
    ends = ["2024-01-01", "2024-01-03", "2024-01-05"]

    weights = average_uniqueness(starts, ends, CALENDAR)

    assert weights == pytest.approx([1.0, 1.0, 1.0])


def test_identical_spans_share_the_weight() -> None:
    weights = average_uniqueness(
        ["2024-01-01", "2024-01-01"], ["2024-01-05", "2024-01-05"], CALENDAR
    )

    assert weights == pytest.approx([0.5, 0.5])


def test_partial_overlap_matches_hand_count() -> None:
    """A=[01-01,01-02]、B=[01-02,01-04]、C=[01-04,01-05]：并发 1/2/1/2/1。"""
    weights = average_uniqueness(
        ["2024-01-01", "2024-01-02", "2024-01-04"],
        ["2024-01-02", "2024-01-04", "2024-01-05"],
        CALENDAR,
    )

    assert weights == pytest.approx([0.75, 2 / 3, 0.75])


def test_trading_calendar_beats_business_days() -> None:
    """只给 3 个交易日时，跨越周末的标签按 3 天算而不是按工作日 5 天。"""
    calendar = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-05"])
    weights = average_uniqueness(
        ["2024-01-01", "2024-01-02"], ["2024-01-02", "2024-01-05"], calendar
    )

    assert weights == pytest.approx([0.75, 0.75])


def test_add_uniqueness_appends_the_column() -> None:
    labels = pd.DataFrame(
        {
            "t0": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "t1": pd.to_datetime(["2024-01-05", "2024-01-05"]),
        }
    )

    weighted = add_uniqueness(labels, CALENDAR)

    assert list(weighted["weight"]) == pytest.approx([0.5, 0.5])
    empty = add_uniqueness(pd.DataFrame({"t0": [], "t1": []}), CALENDAR)
    assert "weight" in empty.columns


def test_panel_grouping_keeps_cross_symbol_labels_independent() -> None:
    """同一天不同公司的标签不是同一段价格，按标的分组后都该得 1。"""
    starts = ["2024-01-01", "2024-01-01"]
    ends = ["2024-01-05", "2024-01-05"]
    symbols = ["600519.SH", "000001.SZ"]

    grouped = average_uniqueness(starts, ends, CALENDAR, symbols)
    pooled = average_uniqueness(starts, ends, CALENDAR)

    assert grouped == pytest.approx([1.0, 1.0])
    assert pooled == pytest.approx([0.5, 0.5])


def test_panel_grouping_still_penalises_same_symbol_overlap() -> None:
    starts = ["2024-01-01", "2024-01-01", "2024-01-01"]
    ends = ["2024-01-05", "2024-01-05", "2024-01-05"]
    symbols = ["600519.SH", "600519.SH", "000001.SZ"]

    weights = average_uniqueness(starts, ends, CALENDAR, symbols)

    assert weights == pytest.approx([0.5, 0.5, 1.0])


def test_add_uniqueness_groups_by_symbol_by_default() -> None:
    labels = pd.DataFrame(
        {
            "symbol": ["600519.SH", "000001.SZ"],
            "t0": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "t1": pd.to_datetime(["2024-01-05", "2024-01-05"]),
        }
    )

    assert list(add_uniqueness(labels, CALENDAR)["weight"]) == pytest.approx([1.0, 1.0])
    pooled = add_uniqueness(labels, CALENDAR, by=None)
    assert list(pooled["weight"]) == pytest.approx([0.5, 0.5])


def test_groups_length_must_match() -> None:
    with pytest.raises(ValueError, match="groups 与标签条数不一致"):
        average_uniqueness(["2024-01-01"], ["2024-01-02"], CALENDAR, ["A", "B"])

def test_input_validation() -> None:
    with pytest.raises(ValueError, match="长度不一致"):
        average_uniqueness(["2024-01-01"], ["2024-01-02", "2024-01-03"], CALENDAR)
    with pytest.raises(ValueError, match="结束时间早于开始时间"):
        average_uniqueness(["2024-01-05"], ["2024-01-01"], CALENDAR)
    assert average_uniqueness([], [], CALENDAR).size == 0
