"""统计分布原语 —— 纯标准库，不引 scipy。

回测结果的可信度判定要三类数：正态 CDF 与分位（把 z 分数翻成概率）、
t 分布上侧临界值（多重检验校正后的门槛）、以及 Deflated Sharpe（把
「试了多少次」折进 Sharpe 的显著性）。仓里没有 scipy，这几个又都是
短小而稳定的算法，因此在这里自实现。

与 _numeric.py 的分工：那个模块只管 Decimal↔float 边界，不放分布函数。

参考：Numerical Recipes 第三章的不完全 Beta 连分式展开；
Bailey & López de Prado (2014) The Deflated Sharpe Ratio（E[max] 与 PSR）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = [
    "deflated_sharpe",
    "expected_max_sharpe",
    "norm_cdf",
    "norm_ppf",
    "probabilistic_sharpe",
    "t_critical",
    "t_stat_of_mean",
    "t_upper_cdf",
]

_MAX_ITERATIONS = 300
_EPSILON = 3e-16
_TINY = 1e-300
_BISECTION_STEPS = 200
_PPF_BOUND = 40.0
_PPF_POLISH_STEPS = 3
EULER_GAMMA = 0.5772156649015329
NORMAL_KURTOSIS = 3.0


def norm_cdf(value: float) -> float:
    """标准正态累积分布函数。"""
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """不完全 Beta 的连分式部分（Lentz 法）。"""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    result = d
    for m in range(1, _MAX_ITERATIONS + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        result *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < _EPSILON:
            break
    return result


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """正则化不完全 Beta 函数 I_x(a, b)。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def t_upper_cdf(t_stat: float, degrees_of_freedom: float) -> float:
    """Student t 的上侧概率 P(T > t)。"""
    if degrees_of_freedom <= 0.0:
        raise ValueError(f"自由度必须 > 0：{degrees_of_freedom}")
    x = degrees_of_freedom / (degrees_of_freedom + t_stat * t_stat)
    upper_tail = 0.5 * _regularized_incomplete_beta(
        degrees_of_freedom / 2.0, 0.5, x
    )
    return upper_tail if t_stat >= 0.0 else 1.0 - upper_tail


def t_critical(alpha: float, degrees_of_freedom: float) -> float:
    """返回 t 使 P(T > t) = alpha，即单侧 alpha 的临界值。

    alpha 越小门槛越高；自由度越小门槛越高。二分求解，单调性由
    t_upper_cdf 严格递减保证。
    """
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha 须在 (0, 0.5) 内：{alpha}")
    if degrees_of_freedom <= 0.0:
        raise ValueError(f"自由度必须 > 0：{degrees_of_freedom}")
    low = 0.0
    high = 1.0
    while t_upper_cdf(high, degrees_of_freedom) > alpha:
        high *= 2.0
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (low + high)
        if t_upper_cdf(middle, degrees_of_freedom) > alpha:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)

def _norm_pdf(value: float) -> float:
    """标准正态密度，Newton 抛光要用。"""
    return math.exp(-0.5 * value * value) / math.sqrt(2.0 * math.pi)


def norm_ppf(probability: float) -> float:
    """标准正态分位函数（CDF 的反函数）。

    先二分保证落在正确分支，再用 Newton 抛光到机器精度。二分区间取
    ±40，便于覆盖到 1e-16 量级的尾部概率。
    """
    if not 0.0 < probability < 1.0:
        raise ValueError(f"概率须在 (0, 1) 内：{probability}")
    low = -_PPF_BOUND
    high = _PPF_BOUND
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (low + high)
        if norm_cdf(middle) < probability:
            low = middle
        else:
            high = middle
    root = 0.5 * (low + high)
    for _ in range(_PPF_POLISH_STEPS):
        density = _norm_pdf(root)
        if density <= 0.0:
            break
        root -= (norm_cdf(root) - probability) / density
    return root


def expected_max_sharpe(sr_std: float, n_trials: int) -> float:
    """零 alpha 假设下 n 次独立试验的最大 Sharpe 期望。

    sr_std 是各次试验 Sharpe 的离散度，n_trials 是试验次数。只试过一次时
    没有「最大值」可言，返回 0（不做任何折减）。公式忽略试验之间的相关性，
    相邻参数其实是同一个假设——这一层保守性由调用方知道就行，别在这里编。
    """
    if sr_std < 0.0:
        raise ValueError(f"Sharpe 离散度不能为负：{sr_std}")
    if n_trials <= 1:
        return 0.0
    tails = norm_ppf(1.0 - 1.0 / n_trials)
    tails_scaled = norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return sr_std * ((1.0 - EULER_GAMMA) * tails + EULER_GAMMA * tails_scaled)


def probabilistic_sharpe(
    sr: float,
    n_obs: int,
    benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = NORMAL_KURTOSIS,
) -> float:
    """PSR：观察到的 Sharpe 超过 benchmark 的概率。

    分母是 Lo (2002) 的 Sharpe 渐近标准误，带偏度与峰度修正；正态收益时
    退化成 1/sqrt(n-1)。偏度、峰度用非超额口径（正态 = 3）。
    """
    if n_obs < 2:
        raise ValueError(f"算 Sharpe 显著性至少要 2 个观测：{n_obs}")
    variance_term = 1.0 - skew * sr + 0.25 * (kurtosis - 1.0) * sr * sr
    if variance_term <= 0.0:
        raise ValueError(f"Sharpe 标准误无定义（方差项 {variance_term:g} <= 0）")
    z_score = (sr - benchmark) * math.sqrt(n_obs - 1.0) / math.sqrt(variance_term)
    return norm_cdf(z_score)


def deflated_sharpe(
    sr: float,
    n_obs: int,
    sr_std: float,
    n_trials: int,
    skew: float = 0.0,
    kurtosis: float = NORMAL_KURTOSIS,
) -> float:
    """DSR：把「试了 n_trials 次」折进 Sharpe 显著性的概率。

    及格线 0.95（Bailey & López de Prado 的常用口径）。sr 必须是**每期**
    口径，不是年化：年化 Sharpe 喂进来会放大 sqrt(每年期数) 倍。
    """
    benchmark = expected_max_sharpe(sr_std, n_trials)
    return probabilistic_sharpe(sr, n_obs, benchmark, skew, kurtosis)


def t_stat_of_mean(values: Sequence[float]) -> float:
    """收益序列的均值是否显著不为零：mean / (样本标准差 / sqrt(n))。

    这就是账本「t值」的口径——同一串收益算出来的唯一一个数，谁算都一样。
    方差为 0 时抛 ValueError：全等值的序列均值再大也没有分布可言。
    """
    count = len(values)
    if count < 2:
        raise ValueError(f"算 t 值至少要 2 个观测：{count}")
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / (count - 1)
    if variance <= 0.0:
        raise ValueError("收益序列方差为 0，t 值无定义")
    return mean / math.sqrt(variance / count)
