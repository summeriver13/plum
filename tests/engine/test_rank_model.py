"""截面排序模型的口径测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.baselines import annualize, baselines
from plum.engine.backtest.analysis.rank_model import (
    RidgeFit,
    fit_ridge,
    portfolio_returns,
    quintile_returns,
    rank_ic,
    ridge_predict,
    selection_returns,
    smooth_predictions,
    top_quantile_returns,
    top_quantile_rows,
)


def test_ridge_matches_least_squares() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 3))
    y = x @ np.array([1.5, -2.0, 0.5]) + 4.0 + rng.normal(scale=0.1, size=60)

    fit = fit_ridge(x, y, alpha=1e-8)
    design = np.column_stack([np.ones(60), x])
    expected, *_ = np.linalg.lstsq(design, y, rcond=None)

    assert fit.intercept == pytest.approx(expected[0], abs=1e-4)
    assert fit.weights == pytest.approx(expected[1:], abs=1e-4)


def test_weighted_fit_matches_hand_calculation() -> None:
    """一行特征、三行样本的手算解：加权中心化后 w = Σw·(x-x̄)(y-ȳ) / (Σw·(x-x̄)² + α)。"""
    x = np.array([[1.0], [2.0], [3.0]])
    y = np.array([2.0, 4.0, 9.0])
    w = np.array([1.0, 2.0, 1.0])

    fit = fit_ridge(x, y, sample_weight=w, alpha=0.5)

    total = w.sum()
    x_mean = (x[:, 0] * w).sum() / total
    y_mean = (y * w).sum() / total
    numerator = (w * (x[:, 0] - x_mean) * (y - y_mean)).sum()
    denominator = (w * (x[:, 0] - x_mean) ** 2).sum() + 0.5
    assert fit.weights[0] == pytest.approx(numerator / denominator)
    assert fit.intercept == pytest.approx(y_mean - x_mean * fit.weights[0])


def test_alpha_shrinks_weights() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(50, 2))
    y = x @ np.array([3.0, -3.0])

    plain = np.abs(fit_ridge(x, y, alpha=1e-6).weights)
    shrunk = np.abs(fit_ridge(x, y, alpha=10.0).weights)

    assert (shrunk <= plain + 1e-12).all()
    assert shrunk.sum() < plain.sum()


def test_constant_target_gives_constant_prediction() -> None:
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.full(4, 5.0)

    fit = fit_ridge(x, y, alpha=1.0)

    assert ridge_predict(fit, x) == pytest.approx(np.full(4, 5.0))
    assert fit.weights[0] == pytest.approx(0.0, abs=1e-12)


def test_fit_drops_nan_rows_and_validates() -> None:
    x = np.array([[1.0], [np.nan], [3.0], [4.0]])
    y = np.array([1.0, 2.0, 3.0, np.nan])

    fit = fit_ridge(x, y, alpha=1e-8)

    assert np.isfinite(fit.weights).all()
    with pytest.raises(ValueError, match="正则必须为正"):
        fit_ridge(x, y, alpha=0.0)
    with pytest.raises(ValueError, match="样本权重不能为负"):
        fit_ridge(np.ones((3, 1)), np.ones(3), sample_weight=[1.0, -1.0, 1.0])
    with pytest.raises(ValueError, match="有效样本不足"):
        fit_ridge(np.ones((1, 1)), np.ones(1))
    with pytest.raises(ValueError, match="特征列数不符"):
        ridge_predict(RidgeFit(weights=np.ones(2), intercept=0.0), np.ones((3, 1)))


def _ic_frame(predictions: list[float], forward: list[float], day: str = "2024-01-31") -> pd.DataFrame:
    size = len(predictions)
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime([day] * size),
            "symbol": [f"{index:06d}.SZ" for index in range(size)],
            "prediction": predictions,
            "forward": forward,
        }
    )


def test_rank_ic_is_one_for_monotone_agreement() -> None:
    predictions = list(np.linspace(0.0, 1.0, 20))
    forward = list(np.linspace(0.0, 0.1, 20))

    assert rank_ic(_ic_frame(predictions, forward)) == pytest.approx(1.0)
    assert rank_ic(_ic_frame(predictions, forward[::-1])) == pytest.approx(-1.0)


def test_rank_ic_averages_across_days() -> None:
    perfect = _ic_frame(list(range(20)), list(range(20)), "2024-01-31")
    inverse = _ic_frame(list(range(20)), list(range(19, -1, -1)), "2024-02-29")

    assert rank_ic(pd.concat([perfect, inverse], ignore_index=True)) == pytest.approx(0.0)


def test_rank_ic_skips_thin_cross_sections() -> None:
    thin = _ic_frame([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="没有足够的截面样本"):
        rank_ic(thin)


def test_top_quantile_returns_and_turnover() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                ["2024-01-31"] * 5 + ["2024-02-29"] * 5
            ),
            "symbol": [f"S{index}" for index in range(10)],
            "prediction": [5.0, 4.0, 3.0, 2.0, 1.0, 5.0, 1.0, 4.0, 3.0, 2.0],
            "forward": [0.10, 0.20, 0.30, 0.40, 0.50, 0.10, 0.20, 0.30, 0.40, 0.50],
        }
    )

    gross, turnover = top_quantile_returns(frame, quantile=0.4)

    # 第一天买 S0/S1（预测 5/4），收益均值 0.15；换手 1.0
    assert gross.loc[pd.Timestamp("2024-01-31")] == pytest.approx(0.15)
    assert turnover.loc[pd.Timestamp("2024-01-31")] == pytest.approx(1.0)
    # 第二天买 S5/S7，与前一天完全不重叠 → 换手 1.0；收益 (0.10+0.30)/2
    assert gross.loc[pd.Timestamp("2024-02-29")] == pytest.approx(0.20)
    assert turnover.loc[pd.Timestamp("2024-02-29")] == pytest.approx(1.0)


def test_turnover_counts_partial_replacement() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-31"] * 4 + ["2024-02-29"] * 4),
            "symbol": ["A", "B", "C", "D", "A", "C", "E", "F"],
            "prediction": [4.0, 3.0, 2.0, 1.0, 4.0, 3.0, 2.0, 1.0],
            "forward": [0.01, 0.02, 0.03, 0.04, 0.01, 0.02, 0.03, 0.04],
        }
    )

    _, turnover = top_quantile_returns(frame, quantile=0.5)

    # 第二天持仓 {A, C}，与 {A, B} 对称差 2 只 → 2/2/2 = 0.5
    assert turnover.loc[pd.Timestamp("2024-02-29")] == pytest.approx(0.5)


def test_quantile_validation_and_missing_columns() -> None:
    frame = _ic_frame(list(range(10)), list(range(10)))
    with pytest.raises(ValueError, match="分位必须严格"):
        top_quantile_returns(frame, quantile=1.0)
    with pytest.raises(ValueError, match="缺少列"):
        rank_ic(frame.drop(columns=["forward"]))


def test_selection_returns_reports_tail_robust_aggregates() -> None:
    """等权组合的均值会被极端样本拉高：中位与截尾要能分别取到。"""
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-31"] * 100),
            "symbol": [f"S{index:03d}" for index in range(100)],
            "prediction": list(range(100)),
            "forward": [0.01] * 95 + [-0.01] * 4 + [10.0],
        }
    )

    mean = selection_returns(frame, quantile=0.5)
    median = selection_returns(frame, quantile=0.5, aggregate="median")
    trimmed = selection_returns(frame, quantile=0.5, aggregate="trimmed")

    day = pd.Timestamp("2024-01-31")
    assert mean.loc[day] == pytest.approx(0.2082)
    assert median.loc[day] == pytest.approx(0.01)
    assert trimmed.loc[day] == pytest.approx(0.0091, abs=1e-3)


def test_selection_returns_validates_arguments() -> None:
    frame = _ic_frame(list(range(10)), list(range(10)))
    with pytest.raises(ValueError, match="未知聚合方式"):
        selection_returns(frame, aggregate="mode")
    with pytest.raises(ValueError, match="缺少列"):
        selection_returns(frame, column="size")


def test_portfolio_returns_prices_each_leg_separately() -> None:
    """多空两条腿各有换手：空头腿按最小分位取，换手与多头腿独立。"""
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-31"] * 4 + ["2024-02-29"] * 4),
            "symbol": ["A", "B", "C", "D", "A", "E", "C", "D"],
            "prediction": [4.0, 3.0, 2.0, 1.0, 4.0, 3.0, 2.0, 1.0],
            "forward": [0.04, 0.03, 0.02, 0.01, 0.05, 0.02, 0.01, -0.01],
        }
    )

    long_gross, long_turn = portfolio_returns(frame, quantile=0.5)
    short_gross, short_turn = portfolio_returns(frame, quantile=0.5, smallest=True)

    # 多头 {A, B} → {A, E}：对称差 2 只 / 2 / 2 = 0.5；空头 {C, D} 两天不变 → 0
    assert long_turn.iloc[1] == pytest.approx(0.5)
    assert short_turn.iloc[1] == pytest.approx(0.0)
    assert short_gross.loc[pd.Timestamp("2024-01-31")] == pytest.approx((0.02 + 0.01) / 2)
    assert long_gross.loc[pd.Timestamp("2024-01-31")] == pytest.approx((0.04 + 0.03) / 2)


def test_portfolio_returns_needs_the_selection_column() -> None:
    frame = _ic_frame(list(range(10)), list(range(10)))
    with pytest.raises(ValueError, match="缺少列"):
        portfolio_returns(frame, "size")

def test_top_n_picks_absolute_count_not_fraction() -> None:
    """小资金只能持几十只：持仓数按绝对只数取，不随当日截面厚度漂移。"""
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-31"] * 5 + ["2024-02-29"] * 5),
            "symbol": [f"S{index}" for index in range(10)],
            "prediction": [5.0, 4.0, 3.0, 2.0, 1.0, 5.0, 1.0, 4.0, 3.0, 2.0],
            "forward": [0.10, 0.20, 0.30, 0.40, 0.50, 0.10, 0.20, 0.30, 0.40, 0.50],
        }
    )

    rows = top_quantile_rows(frame, count=2)
    gross, _ = top_quantile_returns(frame, count=2)

    assert rows.groupby("datetime").size().eq(2).all()
    assert gross.loc[pd.Timestamp("2024-01-31")] == pytest.approx(0.15)
    with pytest.raises(ValueError, match="持仓数至少 1 只"):
        top_quantile_rows(frame, count=0)


def _buffer_frame() -> pd.DataFrame:
    """两期四只票：a 从第一跌到第三，b 顶上；现金口径都满仓。"""
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-31"] * 4 + ["2024-02-29"] * 4),
            "symbol": ["a", "b", "c", "d"] * 2,
            "prediction": [1.0, 0.9, 0.8, 0.7, 0.4, 1.0, 0.9, 0.8],
            "forward": [0.0, 0.0, 0.0, 0.0, 0.05, 0.10, 0.0, 0.0],
        }
    )


def test_buffer_keeps_a_held_name_that_slips_a_little() -> None:
    frame = _buffer_frame()
    plain_gross, plain_turnover = top_quantile_returns(frame, 0.25)
    kept_gross, kept_turnover = top_quantile_returns(frame, 0.25, buffer=(0.1, 1.0))

    assert plain_gross.to_numpy() == pytest.approx([0.0, 0.10])
    assert plain_turnover.to_numpy() == pytest.approx([1.0, 1.0])
    assert kept_gross.to_numpy() == pytest.approx([0.0, 0.05])
    assert kept_turnover.to_numpy() == pytest.approx([1.0, 0.0])


def test_buffer_drops_a_held_name_past_the_exit_rank() -> None:
    gross, turnover = top_quantile_returns(_buffer_frame(), 0.25, buffer=(0.1, 0.5))

    assert gross.to_numpy() == pytest.approx([0.0, 0.10])
    assert turnover.to_numpy() == pytest.approx([1.0, 1.0])


def test_buffer_fills_up_to_size_instead_of_holding_cash() -> None:
    frame = _buffer_frame()
    february = frame["datetime"] == pd.Timestamp("2024-02-29")
    frame.loc[february, "forward"] = [0.01, 0.10, 0.20, 0.30]
    gross, _ = top_quantile_returns(frame, 0.5, buffer=(0.1, 0.2))

    # 第二期老持仓只剩 b 在「出」分位内，第二个位置要从榜上补 c（0.25），不能留现金（只算 0.10）
    assert gross.to_numpy() == pytest.approx([0.0, (0.10 + 0.20) / 2])


def test_buffer_validates_the_band() -> None:
    with pytest.raises(ValueError, match="缓冲带须满足"):
        top_quantile_returns(_buffer_frame(), 0.25, buffer=(0.3, 0.2))


def test_smooth_predictions_trails_and_cuts_flips() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"] * 2),
            "symbol": ["a"] * 3 + ["b"] * 3,
            "prediction": [1.0, 0.2, 1.0, 0.5, 0.6, 0.5],
            "forward": [0.03, 0.03, 0.03, 0.0, 0.0, 0.0],
        }
    )
    smoothed = smooth_predictions(frame, 3)

    assert smoothed["prediction"].to_numpy() == pytest.approx([1.0, 0.6, 0.7333333, 0.5, 0.55, 0.5333333])
    _, plain_turnover = top_quantile_returns(frame, 0.5)
    _, smooth_turnover = top_quantile_returns(smoothed, 0.5)
    assert plain_turnover.sum() > smooth_turnover.sum()


def test_smooth_predictions_validates() -> None:
    with pytest.raises(ValueError, match="平滑期数至少 1"):
        smooth_predictions(_buffer_frame(), 0)
    with pytest.raises(ValueError, match="缺少列：prediction"):
        smooth_predictions(_buffer_frame().drop(columns=["prediction"]))


def test_baselines_carry_untradable_short_leg() -> None:
    """ADR-0019：空头腿与多空价差只作理论诊断，标签要写明不可空。"""
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-31"] * 4),
            "symbol": ["A", "B", "C", "D"],
            "prediction": [4.0, 3.0, 2.0, 1.0],
            "ret": [0.04, 0.02, -0.01, -0.03],
            "size": [1e9, 2e9, 3e9, 4e9],
        }
    )

    curves = baselines(frame, count=2, cost_bp=20.0)

    # 建仓换手记 1，20bp 往返 → 成本 0.002
    assert curves["多头腿（扣成本）"].iloc[0] == pytest.approx(0.03 - 0.002)
    assert curves["空头腿（扣成本，理论，不可空）"].iloc[0] == pytest.approx(-0.02 - 0.002)
    assert annualize(pd.Series([0.01] * 12)) == pytest.approx(1.01**12 - 1.0)


def test_quintile_returns_puts_the_highest_prediction_in_q1() -> None:
    """Q1 = 预测最高的一档：别把档位标签和方向搞反，反了会把 alpha 读成空头。"""
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-31"] * 10),
            "symbol": [f"S{index}" for index in range(10)],
            "prediction": [float(index) for index in range(10)],
            "forward": [0.01 * index for index in range(10)],
        }
    )

    curves = quintile_returns(frame, n=5, cost_bp=0.0)

    assert curves.columns.tolist() == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    assert curves["Q1"].iloc[0] == pytest.approx((0.08 + 0.09) / 2)
    assert curves["Q5"].iloc[0] == pytest.approx((0.00 + 0.01) / 2)


def test_quintile_returns_charges_each_bucket_its_own_turnover() -> None:
    rows = [
        {
            "datetime": pd.Timestamp(month),
            "symbol": f"S{index}",
            "prediction": float(index),
            "forward": 0.01 * index,
        }
        for month in ("2024-01-31", "2024-02-29")
        for index in range(10)
    ]

    curves = quintile_returns(pd.DataFrame(rows), n=5, cost_bp=20.0)

    # 名单一期不变：首期建仓换手记 1（扣 20bp），二期零换手、零成本
    assert curves["Q1"].iloc[0] == pytest.approx((0.08 + 0.09) / 2 - 0.002)
    assert curves["Q1"].iloc[1] == pytest.approx((0.08 + 0.09) / 2)


def test_quintile_returns_validates_arguments() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-31"] * 4),
            "symbol": ["A", "B", "C", "D"],
            "prediction": [4.0, 3.0, 2.0, 1.0],
            "forward": [0.04, 0.03, 0.02, 0.01],
        }
    )
    with pytest.raises(ValueError, match="至少 2"):
        quintile_returns(frame, n=1)
    with pytest.raises(ValueError, match="缺少列"):
        quintile_returns(frame, column="score")
