"""元标签与仓位的口径测试：prob 满额、gross 留现金、filter 只留高信心的名字。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.meta import (
    bet_size,
    meta_labels,
    run_meta,
    selected_names,
)

SYMBOLS = 40
HORIZON = 21
CUT = pd.Timestamp("2021-12-31")


def _panel() -> pd.DataFrame:
    """prediction 只由 x0 决定（一级模型），forward 另受 x1 影响（二级模型能学到）。"""
    rng = np.random.default_rng(7)
    rows = []
    for day in pd.date_range("2020-01-31", "2023-12-31", freq="ME"):
        for index in range(SYMBOLS):
            x0 = float(rng.normal())
            x1 = float(rng.normal())
            edge = 0.02 * x0 + 0.03 * x1
            rows.append(
                {
                    "datetime": day,
                    "symbol": f"S{index:02d}",
                    "t0": day,
                    "t1": day + pd.Timedelta(days=HORIZON),
                    "weight": 1.0,
                    "x0": x0,
                    "x1": x1,
                    "prediction": x0,
                    "target": np.sign(edge),
                    "forward": edge + 0.01 * float(rng.normal()),
                }
            )
    return pd.DataFrame(rows)


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    inside = frame[frame["datetime"] <= CUT]
    return inside, frame[frame["datetime"] > CUT]


def test_bet_size_is_zero_at_or_below_half() -> None:
    assert bet_size([0.1, 0.4, 0.5]).tolist() == [0.0, 0.0, 0.0]


def test_bet_size_rises_with_confidence_and_caps_at_one() -> None:
    sizes = bet_size([0.55, 0.65, 0.75, 0.9, 0.999])

    assert np.all(np.diff(sizes) > 0)
    assert sizes[-1] <= 1.0
    assert sizes[-1] > 0.9


def test_selected_names_keeps_the_daily_top_quantile() -> None:
    frame = _panel()
    held = selected_names(frame, 0.2)
    rest = frame.drop(index=held.index)

    assert held.groupby("datetime").size().eq(int(SYMBOLS * 0.2)).all()
    assert (held.groupby("datetime")["prediction"].min() >= rest.groupby("datetime")["prediction"].max()).all()


def test_meta_labels_mark_positive_forward() -> None:
    held = meta_labels(_panel(), 0.2)

    assert set(held["meta"].unique()) <= {0.0, 1.0}
    assert held["meta"].mean() == pytest.approx(float((held["forward"] > 0).mean()))


def test_filter_drops_the_low_confidence_half() -> None:
    inside, outside = _split(_panel())

    result = run_meta(inside, outside, ("x0", "x1"), mode="filter", quantile=0.2)

    assert 0.2 < result.dropped < 0.8
    assert result.exposure == pytest.approx(1.0)
    assert result.curve["net"].mean() > 0.0


def test_prob_mode_is_fully_invested_but_gross_leaves_cash() -> None:
    inside, outside = _split(_panel())

    full = run_meta(inside, outside, ("x0", "x1"), mode="prob", quantile=0.2)
    scaled = run_meta(inside, outside, ("x0", "x1"), mode="gross", quantile=0.2)

    assert full.exposure == pytest.approx(1.0)
    assert 0.0 < scaled.exposure < 1.0


def test_cost_lowers_net_returns() -> None:
    inside, outside = _split(_panel())

    free = run_meta(inside, outside, ("x0", "x1"), mode="filter", quantile=0.2)
    charged = run_meta(inside, outside, ("x0", "x1"), mode="filter", quantile=0.2, cost_bp=100.0)

    assert charged.curve["net"].mean() < free.curve["net"].mean()


def test_unknown_mode_is_rejected() -> None:
    inside, outside = _split(_panel())

    with pytest.raises(ValueError, match="仓位模式只能是"):
        run_meta(inside, outside, ("x0", "x1"), mode="kelly")
