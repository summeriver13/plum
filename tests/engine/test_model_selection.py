"""model_selection 的口径测试：折外 IC 挑 alpha，purged 切折不偷看未来。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.model_selection import (
    ALPHA_FRACTIONS,
    fit_selected,
    select_alpha,
)

DAYS = pd.bdate_range("2024-01-01", periods=160)
SYMBOLS = [f"{index:06d}.SZ" for index in range(40)]


def _frame(target_of) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for day in DAYS:
        noise = rng.normal(size=len(SYMBOLS))
        for step, symbol in enumerate(SYMBOLS):
            x0 = float(rng.normal())
            x1 = float(rng.normal())
            rows.append(
                {
                    "datetime": day,
                    "symbol": symbol,
                    "t0": day,
                    "t1": day + pd.Timedelta(days=10),
                    "x0": x0,
                    "x1": x1,
                    "target": target_of(x0, x1, float(noise[step])),
                    "forward": 0.02 * x0 + 0.01 * float(noise[step]),
                    "weight": 0.5,
                }
            )
    return pd.DataFrame(rows)


def test_fraction_maximizes_fold_out_ic() -> None:
    """挑的倍数必须是折外 IC 最高的那个，绝对 alpha 按全样本权重和换算。"""
    frame = _frame(lambda x0, x1, noise: 0.6 * x0 - 0.4 * x1 + 0.5 * noise)

    result = select_alpha(frame, ("x0", "x1"), n_splits=4, criterion="ic")

    assert result.fraction in ALPHA_FRACTIONS
    assert result.scores.loc[result.fraction] == result.scores.max()
    assert result.alpha == pytest.approx(result.fraction * float(frame["weight"].sum()))
    assert len(result.fold_scores) == result.folds == 4
    assert result.samples == len(frame)


def test_mse_falls_with_regularization_which_is_why_it_is_not_the_criterion() -> None:
    """信噪比极低时压得越狠折外 MSE 越小，照 MSE 挑就会挑最大 alpha、把排序压平。"""
    frame = _frame(lambda x0, x1, noise: 0.02 * x0 + noise)

    result = select_alpha(frame, ("x0", "x1"), n_splits=4, criterion="ic")

    assert result.mse.loc[max(ALPHA_FRACTIONS)] < result.mse.loc[min(ALPHA_FRACTIONS)]


def test_informative_features_give_high_fold_out_ic() -> None:
    frame = _frame(lambda x0, x1, noise: x0 + 0.3 * noise)

    result = select_alpha(frame, ("x0", "x1"), n_splits=4, criterion="ic")

    assert result.scores.loc[result.fraction] > 0.5


def test_pure_noise_gives_near_zero_ic() -> None:
    """目标与特征无关时折外 IC 应当接近 0，不能被挑参数的动作抬起来。"""
    frame = _frame(lambda x0, x1, noise: noise)

    result = select_alpha(frame, ("x0", "x1"), n_splits=4, criterion="ic")

    assert abs(result.scores.loc[result.fraction]) < 0.2


def test_selection_is_order_independent() -> None:
    """乱序输入必须给出同一个 alpha：切折依赖 t0 单调，排序在内部。"""
    frame = _frame(lambda x0, x1, noise: 0.5 * x0 - 0.5 * x1 + 0.5 * noise)

    ordered = select_alpha(frame, ("x0", "x1"), n_splits=3, criterion="ic")
    shuffled = select_alpha(
        frame.sample(frac=1.0, random_state=3), ("x0", "x1"), n_splits=3, criterion="ic"
    )

    assert shuffled.fraction == ordered.fraction
    assert shuffled.fold_scores == pytest.approx(ordered.fold_scores)


def test_fit_selected_refits_on_all_samples() -> None:
    frame = _frame(lambda x0, x1, noise: x0 + 0.3 * noise)

    fit, result = fit_selected(frame, ("x0", "x1"), n_splits=3, criterion="ic")

    assert fit.features == ("x0", "x1")
    assert fit.weights.shape == (2,)
    assert result.fraction in ALPHA_FRACTIONS
    assert result.samples == len(frame)


def test_thin_cross_section_refuses_to_select() -> None:
    """截面凑不够 rank_ic 的最小样本数时直接报错，不拿 nan 去比大小。"""
    frame = _frame(lambda x0, x1, noise: x0 + noise)
    thin = frame.loc[frame["symbol"] < "000003.SZ"]

    with pytest.raises(ValueError, match="打不出分"):
        select_alpha(thin, ("x0", "x1"), n_splits=3, criterion="ic")


def test_missing_columns_are_reported() -> None:
    frame = _frame(lambda x0, x1, noise: x0).drop(columns=["weight"])

    with pytest.raises(ValueError, match="缺少列"):
        select_alpha(frame, ("x0", "x1"))


def test_empty_alpha_grid_is_rejected() -> None:
    frame = _frame(lambda x0, x1, noise: x0)

    with pytest.raises(ValueError, match="至少要给一个候选 alpha"):
        select_alpha(frame, ("x0", "x1"), fractions=())

def test_default_criterion_scores_the_top_quantile_portfolio() -> None:
    """默认按折外前 20% 净收益挑：分数就是每期净收益，必须跟着占比同步。"""
    frame = _frame(lambda x0, x1, noise: x0 + 0.3 * noise)

    result = select_alpha(frame, ("x0", "x1"), n_splits=3)

    assert result.criterion == "top"
    assert result.scores.name == "折外前 20% 净收益"
    assert result.scores.loc[result.fraction] == result.scores.max()
    assert len(result.fold_scores) == result.folds == 3
    assert abs(result.scores.loc[result.fraction]) < 0.2


def test_cost_drag_lowers_the_portfolio_score() -> None:
    """成本越高同样的候选表分数越低——准则真的扣到了成本。"""
    frame = _frame(lambda x0, x1, noise: x0 + 0.3 * noise)

    cheap = select_alpha(frame, ("x0", "x1"), n_splits=3, cost_bp=0.0)
    dear = select_alpha(frame, ("x0", "x1"), n_splits=3, cost_bp=200.0)

    assert dear.scores.max() < cheap.scores.max()


def test_top_criterion_needs_the_forward_column() -> None:
    frame = _frame(lambda x0, x1, noise: x0).drop(columns=["forward"])

    with pytest.raises(ValueError, match="缺少列"):
        select_alpha(frame, ("x0", "x1"))


def test_unknown_criterion_is_rejected() -> None:
    frame = _frame(lambda x0, x1, noise: x0)

    with pytest.raises(ValueError, match="准则只能是"):
        select_alpha(frame, ("x0", "x1"), criterion="sharpe")
