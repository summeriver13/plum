"""Tests for statistical distribution primitives."""

from statistics import NormalDist

import pytest

from plum.engine.backtest.analysis._stats import (
    deflated_sharpe,
    expected_max_sharpe,
    norm_cdf,
    norm_ppf,
    probabilistic_sharpe,
    t_critical,
    t_stat_of_mean,
    t_upper_cdf,
)


@pytest.mark.parametrize(
    ("alpha", "degrees_of_freedom", "expected"),
    [
        (0.025, 1, 12.706205),
        (0.025, 10, 2.228139),
        (0.025, 30, 2.042272),
        (0.025, 120, 1.979930),
        (0.005, 10, 3.169273),
        (0.05, 1000, 1.646379),
        (0.025, 1_000_000, 1.959966),
    ],
)
def test_t_critical_matches_table(
    alpha: float, degrees_of_freedom: float, expected: float
) -> None:
    """临界值与 t 分布表逐条对齐（6 位小数）。"""
    assert t_critical(alpha, degrees_of_freedom) == pytest.approx(expected, rel=1e-6)


def test_t_upper_cdf_is_symmetric() -> None:
    assert t_upper_cdf(2.0, 10) + t_upper_cdf(-2.0, 10) == pytest.approx(1.0)


def test_t_critical_inverts_t_upper_cdf() -> None:
    critical = t_critical(5e-5, 1000)
    assert t_upper_cdf(critical, 1000) == pytest.approx(5e-5, rel=1e-6)


def test_t_critical_rises_with_trials() -> None:
    """扫的格数越多，Bonferroni 门槛越高。"""
    few = t_critical(0.05, 1000)
    many = t_critical(0.05 / 100, 1000)
    more = t_critical(0.05 / 10_000, 1000)
    assert few < many < more


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-1.959963985, 0.025),
        (-1.0, 0.158655254),
        (0.0, 0.5),
        (1.0, 0.841344746),
        (1.959963985, 0.975),
    ],
)
def test_norm_cdf_matches_known(value: float, expected: float) -> None:
    assert norm_cdf(value) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.9, -0.01])
def test_t_critical_rejects_out_of_range_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        _ = t_critical(alpha, 10)


@pytest.mark.parametrize("degrees_of_freedom", [0.0, -5.0])
def test_t_distribution_rejects_bad_dof(degrees_of_freedom: float) -> None:
    with pytest.raises(ValueError, match="自由度"):
        _ = t_upper_cdf(1.0, degrees_of_freedom)


def test_t_stat_of_mean_matches_hand_computation() -> None:
    sample = [0.01, -0.005, 0.02, 0.0, 0.015]
    assert t_stat_of_mean(sample) == pytest.approx(1.725324, rel=1e-6)


def test_t_stat_of_mean_is_scale_invariant() -> None:
    sample = [0.01, -0.005, 0.02, 0.0, 0.015]
    assert t_stat_of_mean([value * 100 for value in sample]) == pytest.approx(
        t_stat_of_mean(sample), rel=1e-12
    )


def test_t_stat_of_mean_flips_sign_with_negation() -> None:
    sample = [0.01, -0.005, 0.02, 0.0, 0.015]
    assert t_stat_of_mean([-value for value in sample]) == pytest.approx(
        -t_stat_of_mean(sample), rel=1e-12
    )


def test_t_stat_of_mean_rejects_short_sample() -> None:
    with pytest.raises(ValueError, match="至少要 2 个观测"):
        _ = t_stat_of_mean([0.01])


def test_t_stat_of_mean_rejects_zero_variance() -> None:
    with pytest.raises(ValueError, match="方差为 0"):
        _ = t_stat_of_mean([0.01, 0.01, 0.01])


@pytest.mark.parametrize("probability", [0.001, 0.025, 0.5, 0.9, 0.9632121, 0.975, 0.999])
def test_norm_ppf_matches_stdlib_normaldist(probability: float) -> None:
    """分位函数与标准库 NormalDist 对照（独立实现，互为参照）。"""
    assert norm_ppf(probability) == pytest.approx(NormalDist().inv_cdf(probability), abs=1e-10)


def test_norm_ppf_inverts_norm_cdf() -> None:
    for value in (-3.0, -0.5, 0.0, 0.5, 2.7):
        assert norm_ppf(norm_cdf(value)) == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize("probability", [0.0, 1.0, -0.1, 1.5])
def test_norm_ppf_rejects_out_of_range(probability: float) -> None:
    with pytest.raises(ValueError, match="概率须在"):
        _ = norm_ppf(probability)


def test_expected_max_sharpe_is_zero_for_single_trial() -> None:
    """只试过一次就无所谓「最大值」，不做折减。"""
    assert expected_max_sharpe(0.1, 1) == 0.0


def test_expected_max_sharpe_matches_bailey_lopez_formula() -> None:
    """N=10、离散度 1 时 E[max] = 1.574598（Bailey & López de Prado 2014）。"""
    assert expected_max_sharpe(1.0, 10) == pytest.approx(1.574598, rel=1e-6)


def test_expected_max_sharpe_grows_with_trials() -> None:
    values = [expected_max_sharpe(0.05, n) for n in (2, 10, 100, 1000)]
    assert values == sorted(values)


def test_expected_max_sharpe_rejects_negative_spread() -> None:
    with pytest.raises(ValueError, match="离散度不能为负"):
        _ = expected_max_sharpe(-0.1, 10)


def test_probabilistic_sharpe_is_half_at_benchmark() -> None:
    assert probabilistic_sharpe(0.05, 100, benchmark=0.05) == pytest.approx(0.5)


def test_probabilistic_sharpe_normal_case_matches_closed_form() -> None:
    """正态收益下退化成 Φ(SR * sqrt(n-1) / sqrt(1 + SR^2/2))。"""
    sr, n_obs = 0.1, 100
    expected = norm_cdf(sr * (n_obs - 1) ** 0.5 / (1.0 + 0.5 * sr * sr) ** 0.5)
    assert probabilistic_sharpe(sr, n_obs) == pytest.approx(expected)


def test_probabilistic_sharpe_rejects_short_sample() -> None:
    with pytest.raises(ValueError, match="至少要 2 个观测"):
        _ = probabilistic_sharpe(0.1, 1)


def test_deflated_sharpe_equals_psr_against_expected_max() -> None:
    sr, n_obs, sr_std, trials = 0.11, 500, 0.03, 20
    benchmark = expected_max_sharpe(sr_std, trials)
    assert deflated_sharpe(sr, n_obs, sr_std, trials) == pytest.approx(
        probabilistic_sharpe(sr, n_obs, benchmark)
    )


def test_deflated_sharpe_falls_as_trials_multiply() -> None:
    """同一个 Sharpe，试的次数越多越不可信。"""
    values = [deflated_sharpe(0.08, 1200, 0.0289, n) for n in (1, 10, 100)]
    assert values[0] > values[1] > values[2]
