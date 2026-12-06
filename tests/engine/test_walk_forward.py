"""滚动再训练的口径测试：训练集只能收已实现标签，且真按间隔重拟合。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.model_selection import sample_arrays
from plum.engine.backtest.analysis.rank_model import fit_ridge, rank_ic, ridge_predict
from plum.engine.backtest.analysis.walk_forward import refit_dates, walk_forward_predictions

FLIP = pd.Timestamp("2022-01-01")
SYMBOLS = 20
HORIZON = 21


def _frame() -> pd.DataFrame:
    """x0 与收益的关系在 2022 年翻符号：不重拟合的模型在 2022 之后必然失效。"""
    rng = np.random.default_rng(11)
    days = pd.date_range("2019-01-31", "2024-12-31", freq="ME")
    rows = []
    for day in days:
        sign = -1.0 if day >= FLIP else 1.0
        for index in range(SYMBOLS):
            x0 = float(rng.normal())
            edge = sign * 0.1 * x0
            rows.append(
                {
                    "datetime": day,
                    "symbol": f"S{index:03d}",
                    "t0": day,
                    "t1": day + pd.Timedelta(days=HORIZON),
                    "weight": 1.0,
                    "x0": x0,
                    "x1": float(rng.normal()),
                    "target": edge,
                    "forward": edge + 0.01 * float(rng.normal()),
                }
            )
    return pd.DataFrame(rows)


def _scores(scored: pd.DataFrame) -> pd.Series:
    return scored.set_index(["datetime", "symbol"])["prediction"]


def test_predictions_start_at_the_first_refit_date() -> None:
    scored = walk_forward_predictions(_frame(), ("x0", "x1"), start="2022-01-31")

    assert scored["datetime"].min() == pd.Timestamp("2022-01-31")
    assert scored["prediction"].notna().all()


def test_first_window_matches_a_fit_on_settled_rows_only() -> None:
    """首个窗口的预测必须等于「只拿 t1 < 重拟合日 的行」手工拟合的结果。"""
    frame = _frame()
    start = pd.Timestamp("2022-01-31")
    names = ["x0", "x1"]
    settled = frame[frame["t1"] < start]
    x, y, weight = sample_arrays(settled, names)
    fit = fit_ridge(x, y, sample_weight=weight, alpha=0.1 * float(weight.sum()), features=("x0", "x1"))
    window = frame[frame["datetime"] == start].sort_values("symbol")
    expected = ridge_predict(fit, window[names].to_numpy(dtype="float64"))

    scored = walk_forward_predictions(frame, names, start=start, step_months=12)
    first = scored[scored["datetime"] == start]

    assert np.allclose(first["prediction"].to_numpy(), expected)


def test_later_windows_come_from_refitted_models() -> None:
    """关系翻符号后，末期窗口必须由重拟合过的模型给出：与只拟合一次的读数相反。"""
    frame = _frame()
    names = ("x0", "x1")
    tail = frame["datetime"] >= pd.Timestamp("2024-01-31")

    refit = walk_forward_predictions(frame, names, start="2022-01-31", step_months=12)
    once = walk_forward_predictions(frame, names, start="2022-01-31", step_months=10**3)

    assert rank_ic(refit[refit["datetime"] >= pd.Timestamp("2024-01-31")]) != pytest.approx(
        rank_ic(once[once["datetime"] >= pd.Timestamp("2024-01-31")]), abs=1e-6
    )
    assert tail.sum() > 0


def test_refit_dates_reject_zero_step() -> None:
    with pytest.raises(ValueError, match="重拟合间隔至少 1 个月"):
        refit_dates(pd.Timestamp("2022-01-31"), pd.Timestamp("2024-12-31"), 0)


def test_high_min_train_leaves_nothing_to_predict() -> None:
    scored = walk_forward_predictions(
        _frame(), ("x0", "x1"), start="2022-01-31", min_train=10**6
    )

    assert scored.empty
    assert "prediction" in scored.columns


def test_embargo_moves_the_cutoff_back() -> None:
    scored = walk_forward_predictions(
        _frame(), ("x0", "x1"), start="2022-01-31", embargo_days=10**4
    )

    assert scored.empty
