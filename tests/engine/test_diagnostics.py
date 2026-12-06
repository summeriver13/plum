"""因果诊断口径测试：配对差、置换安慰剂、噪声安慰剂与冻结模型的单点干预。

每个测试都在钉一条口径，不是钉实现细节：

- 配对差必须是「逐期相减」而不是「两条曲线相减」，所以自比对要恰好为 0；
- 置换只在同日截面内打乱，所以随机数据不该显著、强对齐必须显著；
- 噪声特征进了模型也不该越闸，否则门槛或实现有洞；
- `do` 必须冻结权重、在标准化之后置零、并且钱包差与「权重差 × 收益」逐期相等。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.diagnostics import (
    CONSERVATION_TOLERANCE,
    counterfactual_do,
    decision_overlap,
    equal_weight_picks,
    intervened_scores,
    noise_feature_placebo,
    paired_difference,
    permutation_placebo,
)
from plum.engine.backtest.analysis.rank_model import RidgeFit, fit_ridge, ridge_predict


def _panel(
    *, days: int = 10, symbols: int = 30, seed: int = 0, signal: float = 0.0
) -> pd.DataFrame:
    """截面标准化的两列特征 + 次期收益；signal 控制 x0 对收益的线性贡献。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-31", periods=days, freq="ME")
    rows: list[dict[str, object]] = []
    for day in dates:
        x0 = rng.standard_normal(symbols)
        x1 = rng.standard_normal(symbols)
        x0 = (x0 - x0.mean()) / x0.std()
        x1 = (x1 - x1.mean()) / x1.std()
        forward = signal * x0 + rng.standard_normal(symbols) * 0.05
        for index in range(symbols):
            rows.append(
                {
                    "datetime": day,
                    "symbol": f"S{index:02d}",
                    "x0": float(x0[index]),
                    "x1": float(x1[index]),
                    "forward": float(forward[index]),
                }
            )
    return pd.DataFrame(rows)


def _fitted(frame: pd.DataFrame, *, alpha: float = 1.0) -> tuple[RidgeFit, np.ndarray]:
    features = ("x0", "x1")
    z = frame[list(features)].to_numpy(dtype="float64")
    fit = fit_ridge(
        z, frame["forward"].to_numpy(dtype="float64"), alpha=alpha, features=features
    )
    return fit, z


def test_decision_overlap_of_identical_books_is_one() -> None:
    frame = _panel(seed=1)
    picks = equal_weight_picks(frame, frame["x0"].to_numpy(), quantile=0.25)
    overlap = decision_overlap(picks, picks)
    assert bool((overlap["jaccard"] == 1.0).all())
    assert bool((overlap["overlap"] == 1.0).all())
    assert bool((overlap["flip"] == 0.0).all())
    assert bool((overlap["n_common"] == overlap["n_a"]).all())


def test_decision_overlap_of_disjoint_books_is_zero() -> None:
    day = pd.Timestamp("2022-01-31")
    left = pd.DataFrame({"datetime": [day, day], "symbol": ["A", "B"]})
    right = pd.DataFrame({"datetime": [day, day], "symbol": ["C", "D"]})
    overlap = decision_overlap(left, right)
    assert overlap.loc[day, "jaccard"] == 0.0
    assert overlap.loc[day, "flip"] == 1.0
    assert overlap.loc[day, "overlap"] == 0.0


def test_decision_overlap_uses_union_of_dates() -> None:
    early = pd.DataFrame({"datetime": [pd.Timestamp("2022-01-31")], "symbol": ["A"]})
    late = pd.DataFrame({"datetime": [pd.Timestamp("2022-02-28")], "symbol": ["A"]})
    overlap = decision_overlap(early, late)
    assert list(overlap.index) == [
        pd.Timestamp("2022-01-31"),
        pd.Timestamp("2022-02-28"),
    ]
    assert bool((overlap["flip"] == 1.0).all())


def test_paired_difference_of_identical_series_is_zero() -> None:
    series = pd.Series([0.01, -0.02, 0.03, 0.00], index=pd.RangeIndex(4))
    diff = paired_difference(series, series)
    assert diff.mean == 0.0
    assert diff.median == 0.0
    assert diff.trimmed == 0.0
    assert diff.t_stat == 0.0
    assert diff.p_better == 0.5
    assert diff.periods == 4


def test_paired_difference_reports_trimmed_median_and_t() -> None:
    base = pd.Series(np.zeros(20))
    spike = np.zeros(20)
    spike[3] = 1.0
    diff = paired_difference(base, pd.Series(spike))
    assert diff.median == 0.0
    assert diff.mean == pytest.approx(0.05)
    assert diff.trimmed == 0.0  # 5% 截尾各去一个，1.0 被去掉
    assert diff.t_stat == pytest.approx(0.05 / (np.std(spike, ddof=1) / np.sqrt(20)))
    assert 0.5 < diff.p_better < 1.0


def test_paired_difference_sign_follows_b_minus_a() -> None:
    base = pd.Series([0.00, 0.01, -0.01, 0.02, 0.00])
    ahead = base + 0.01
    behind = base - 0.01
    assert paired_difference(base, ahead).p_better > 0.5
    assert paired_difference(base, behind).p_better < 0.5


def test_paired_difference_rejects_short_overlap() -> None:
    with pytest.raises(ValueError, match="共同期数不足"):
        paired_difference(pd.Series([0.1]), pd.Series([0.2]))


def test_paired_difference_constant_nonzero_is_infinite() -> None:
    better = paired_difference(pd.Series([0.0, 0.0]), pd.Series([0.02, 0.02]))
    assert better.mean == pytest.approx(0.02)
    assert better.t_stat == float("inf")
    assert better.p_better == 1.0
    worse = paired_difference(pd.Series([0.02, 0.02]), pd.Series([0.0, 0.0]))
    assert worse.t_stat == float("-inf")
    assert worse.p_better == 0.0


def test_permutation_placebo_null_is_centred_on_zero() -> None:
    frame = _panel(days=40, symbols=40, seed=3)
    picks = equal_weight_picks(frame, frame["x0"].to_numpy(), quantile=0.2)
    result = permutation_placebo(
        picks, frame[["datetime", "symbol", "forward"]], n_perm=200, seed=5
    )
    assert result.periods == 40
    assert result.null.size == 200
    standard_error = result.null_std / np.sqrt(200)
    assert abs(result.null_mean) < 4.0 * standard_error
    assert result.p_value > 0.01


def test_permutation_placebo_detects_alignment() -> None:
    frame = _panel(days=30, symbols=30, seed=11)
    picks = equal_weight_picks(frame, frame["x0"].to_numpy(), quantile=0.2)
    marked = frame.merge(
        picks[["datetime", "symbol"]].assign(hot=1.0),
        on=["datetime", "symbol"],
        how="left",
    )
    planted = marked.assign(
        forward=np.where(marked["hot"].fillna(0.0) > 0.0, 0.10, -0.01)
    )
    result = permutation_placebo(
        picks, planted[["datetime", "symbol", "forward"]], n_perm=199, seed=1
    )
    assert result.actual > result.null_mean
    assert result.p_value < 0.01


def test_permutation_placebo_needs_matching_keys() -> None:
    frame = _panel(days=4, symbols=10, seed=2)
    orphan = pd.DataFrame(
        {
            "datetime": frame["datetime"].unique()[:4],
            "symbol": ["Z"] * 4,
            "weight": [1.0] * 4,
        }
    )
    with pytest.raises(ValueError, match="不在收益池里"):
        permutation_placebo(orphan, frame[["datetime", "symbol", "forward"]], n_perm=5)


def test_permutation_placebo_rejects_partial_symbol_mismatch() -> None:
    day = pd.Timestamp("2022-01-31")
    weights = pd.DataFrame(
        {"datetime": [day, day], "symbol": ["A", "B"], "weight": [0.5, 0.5]}
    )
    pool = pd.DataFrame(
        {"datetime": [day, day], "symbol": ["A", "C"], "forward": [0.01, 0.02]}
    )
    with pytest.raises(ValueError, match="代码对不上收益池"):
        permutation_placebo(weights, pool, n_perm=5)


def _training_set(*, days: int = 14, symbols: int = 40, seed: int = 2) -> pd.DataFrame:
    frame = _panel(days=days, symbols=symbols, seed=seed, signal=0.02)
    return frame.assign(
        t0=frame["datetime"],
        t1=frame["datetime"] + pd.Timedelta(days=30),
        target=np.sign(frame["forward"].to_numpy()).astype(int),
        weight=1.0,
    )


def test_noise_feature_placebo_never_promotes() -> None:
    frame = _training_set()
    stamps = np.sort(frame["datetime"].unique())
    cut = len(stamps) // 2
    inside = frame[frame["datetime"].isin(stamps[:cut])]
    outside = frame[frame["datetime"].isin(stamps[cut:])]
    result = noise_feature_placebo(
        inside,
        outside,
        ("x0", "x1"),
        alpha=0.5 * float(len(inside)),
        seeds=(0, 1, 2, 3, 4),
        quantile=0.25,
    )
    assert result.periods == outside["datetime"].nunique()
    assert set(result.rows.index) == {0, 1, 2, 3, 4}
    assert set(result.diffs) == {0, 1, 2, 3, 4}
    assert all(len(series) == result.periods for series in result.diffs.values())
    assert not result.promoted
    assert bool((result.rows["t值"].abs() < 8.0).all())


def test_intervened_scores_equal_setting_the_column_to_zero() -> None:
    frame = _panel(seed=5)
    fit, z = _fitted(frame)
    base = ridge_predict(fit, z)
    do = intervened_scores(fit, z, "x1")
    assert np.allclose(do, base - fit.weights[1] * z[:, 1], atol=1e-12, rtol=0.0)
    zeroed = z.copy()
    zeroed[:, 1] = 0.0
    assert np.array_equal(do, ridge_predict(fit, zeroed))


def test_do_freezes_weights_while_drop_refits() -> None:
    frame = _panel(seed=9)
    frame = frame.assign(x1=0.9 * frame["x0"] + 0.1 * frame["x1"])
    fit, z = _fitted(frame)
    do = intervened_scores(fit, z, "x1")
    refit = fit_ridge(
        z[:, [0]],
        frame["forward"].to_numpy(dtype="float64"),
        alpha=1.0,
        features=("x0",),
    )
    dropped = ridge_predict(refit, z[:, [0]])
    assert float(np.max(np.abs(do - dropped))) > 1e-3


def test_counterfactual_do_leaves_inputs_untouched() -> None:
    frame = _panel(seed=19)
    before = frame.copy(deep=True)
    fit, _ = _fitted(frame)
    counterfactual_do(frame, fit, "x0", quantile=0.3)
    pd.testing.assert_frame_equal(frame, before)


def test_zero_weight_column_changes_nothing() -> None:
    frame = _panel(seed=13)
    fit = RidgeFit(
        weights=np.array([0.5, 0.0]),
        intercept=0.0,
        features=("x0", "x1"),
    )
    result = counterfactual_do(frame, fit, "x1", quantile=0.25, shuffle_repeats=3)
    assert bool((result.main.overlap["flip"] == 0.0).all())
    assert result.main.paired.mean == 0.0
    assert result.main.paired.t_stat == 0.0
    assert result.main.conservation <= CONSERVATION_TOLERANCE
    assert result.shuffle_mean == 0.0
    assert result.shuffle_std == 0.0
    assert result.shuffle_repeats == 3


def test_conservation_holds_when_decisions_flip() -> None:
    frame = _panel(days=8, symbols=40, seed=17)
    fit = RidgeFit(weights=np.array([1.0, 1.0]), intercept=0.0, features=("x0", "x1"))
    result = counterfactual_do(frame, fit, "x0", quantile=0.2, shuffle_repeats=3)
    assert float(result.main.overlap["flip"].mean()) > 0.0
    assert result.main.conservation <= CONSERVATION_TOLERANCE
    wallets = result.main.wallets
    assert np.allclose(
        wallets["diff"].to_numpy(),
        wallets["change"].to_numpy(),
        atol=CONSERVATION_TOLERANCE,
        rtol=0.0,
    )
    assert np.isfinite(result.shuffle_mean)
    assert result.shuffle_std >= 0.0


def test_counterfactual_do_rejects_unknown_or_dirty_columns() -> None:
    frame = _panel(seed=23)
    fit, _ = _fitted(frame)
    with pytest.raises(ValueError, match="特征不在模型里"):
        counterfactual_do(frame, fit, "missing", quantile=0.2)
    dirty = frame.copy()
    dirty.loc[0, "x0"] = np.nan
    with pytest.raises(ValueError, match="非有限值"):
        counterfactual_do(dirty, fit, "x0", quantile=0.2)
