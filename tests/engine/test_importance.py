"""特征重要性的口径测试：谁在起作用要按折外表现判，不按系数判。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.importance import feature_importance

FEATURES = ("x0", "x1", "x2")
DAYS = 160
SYMBOLS = 40
HORIZON = 10


def _frame() -> pd.DataFrame:
    """x0 真起作用，x1 是噪声，x2 每天一个常数（截面里没有区分力）。"""
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2021-01-01", periods=DAYS)
    rows = []
    for step, day in enumerate(days):
        for index in range(SYMBOLS):
            x0 = float(rng.normal())
            rows.append(
                {
                    "datetime": day,
                    "symbol": f"S{index:03d}",
                    "t0": day,
                    "t1": day + pd.Timedelta(days=HORIZON),
                    "weight": 1.0,
                    "x0": x0,
                    "x1": float(rng.normal()),
                    "x2": float(step),
                    "target": 0.02 * x0 + float(rng.normal()),
                    "forward": 0.05 * x0 + 0.01 * float(rng.normal()),
                }
            )
    return pd.DataFrame(rows)


def test_mda_ranks_the_informative_feature_first() -> None:
    frame = _frame()

    series = feature_importance(frame, FEATURES, method="mda", n_splits=3, repeats=3)

    assert series.index[0] == "x0"
    assert series["x0"] > 0.0
    assert series["x1"] < series["x0"]


def test_mda_leaves_a_within_date_constant_at_zero() -> None:
    """只按日期内乱序：每天一个常数的列打乱后一模一样，重要性必须正好是 0。"""
    frame = _frame()

    series = feature_importance(frame, FEATURES, method="mda", n_splits=3, repeats=2)

    assert series["x2"] == pytest.approx(0.0, abs=1e-12)


def test_sfi_ranks_the_informative_feature_first() -> None:
    frame = _frame()

    series = feature_importance(frame, FEATURES, method="sfi", n_splits=3)

    assert series.index[0] == "x0"
    assert series["x0"] > 0.0
    assert series["x1"] < series["x0"]


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="方法只能是"):
        feature_importance(_frame(), FEATURES, method="shap")


def test_zero_repeats_is_rejected() -> None:
    with pytest.raises(ValueError, match="乱序次数至少 1"):
        feature_importance(_frame(), FEATURES, repeats=0)


def test_mda_needs_the_forward_column() -> None:
    frame = _frame().drop(columns=["forward"])

    with pytest.raises(ValueError, match="缺少列"):
        feature_importance(frame, FEATURES)
