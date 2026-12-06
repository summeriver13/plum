"""组合层权重的口径测试：逆波动、HRP、加权收益与换手。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.portfolio import (
    attach_weights,
    daily_returns,
    hrp_weights,
    inverse_vol_weights,
    trailing_cov,
)
from plum.engine.backtest.analysis.rank_model import portfolio_returns


def test_inverse_vol_weights_favour_the_lower_volatility_name() -> None:
    cov = np.array([[1.0, 0.0], [0.0, 4.0]])  # σ = 1 与 2

    weights = inverse_vol_weights(cov)

    assert weights.tolist() == pytest.approx([2.0 / 3.0, 1.0 / 3.0])


def test_hrp_reduces_to_inverse_variance_for_uncorrelated_pair() -> None:
    cov = np.array([[1.0, 0.0], [0.0, 9.0]])  # 方差 1 与 9

    weights = hrp_weights(cov)

    # 两资产互不相关时，簇方差就是各自方差，递归二分给出逆方差权重 0.9 / 0.1
    assert weights.tolist() == pytest.approx([0.9, 0.1])


def test_hrp_diversifies_a_perfectly_correlated_pair() -> None:
    cov = np.array([[1.0, 0.99], [0.99, 1.0]])

    weights = hrp_weights(cov)

    assert weights.sum() == pytest.approx(1.0)
    assert abs(weights[0] - weights[1]) < 0.15  # 同风险同相关，接近等权


def test_hrp_refuses_oversized_baskets() -> None:
    cov = np.eye(200)
    with pytest.raises(ValueError, match="HRP 只支持"):
        hrp_weights(cov)


def _bars(days: int = 80, symbols: tuple[str, ...] = ("600519.SH", "000001.SZ")) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    prices = {symbol: 10.0 for symbol in symbols}
    vols = {symbol: 0.002 if index == 0 else 0.02 for index, symbol in enumerate(symbols)}
    dates = pd.bdate_range("2024-01-01", periods=days)
    for date in dates:
        for symbol in symbols:
            prices[symbol] *= 1.0 + rng.normal(scale=vols[symbol])
            rows.append(
                {
                    "datetime": date,
                    "symbol": symbol,
                    "close": prices[symbol],
                    "adj_factor": 1.0,
                }
            )
    return pd.DataFrame(rows)


def test_attach_weights_uses_only_history_up_to_the_date() -> None:
    bars = _bars()
    days = pd.bdate_range("2024-01-01", periods=80)
    frame = pd.DataFrame(
        {
            "datetime": [days[-1], days[-1]],
            "symbol": ["600519.SH", "000001.SZ"],
            "prediction": [1.0, 0.9],
            "ret": [0.01, 0.02],
        }
    )

    weighted = attach_weights(frame, bars, "inverse_vol")

    first, second = weighted["weight"].tolist()
    assert first + second == pytest.approx(1.0)
    assert first > second  # 低波动的那只拿更多


def test_attach_weights_rejects_unknown_scheme() -> None:
    with pytest.raises(ValueError, match="权重方案只能是"):
        attach_weights(pd.DataFrame({"datetime": [], "symbol": []}), pd.DataFrame(), "mvo")


def test_daily_returns_are_wide_and_shift_free() -> None:
    bars = _bars(days=3, symbols=("600519.SH",))
    wide = daily_returns(bars)

    assert list(wide.columns) == ["600519.SH"]
    assert wide.iloc[0].isna().all()  # 第一行没有前值


def test_trailing_cov_needs_enough_history() -> None:
    bars = _bars(days=10)
    returns = daily_returns(bars)

    empty = trailing_cov(returns, returns.index[-1], ["600519.SH", "000001.SZ"], 60)

    assert empty.size == 0  # 观测不足 min 40，返回空矩阵而不是硬算


def test_weighted_portfolio_returns_use_the_weight_column() -> None:
    frame = pd.DataFrame(
        {
            "datetime": [pd.Timestamp("2024-01-31")] * 2 + [pd.Timestamp("2024-02-29")] * 2,
            "symbol": ["600519.SH", "000001.SZ"] * 2,
            "prediction": [1.0, 0.9, 1.0, 0.9],
            "forward": [0.10, 0.00, 0.10, 0.00],
            "weight": [0.75, 0.25, 0.75, 0.25],
        }
    )

    gross, turnover = portfolio_returns(frame, count=2, weight="weight")

    assert gross.tolist() == pytest.approx([0.075, 0.075])  # 0.75×10% + 0.25×0
    assert turnover.tolist() == pytest.approx([1.0, 0.0])  # 权重不动就不换手


def test_weighted_turnover_counts_partial_rebalances() -> None:
    frame = pd.DataFrame(
        {
            "datetime": [pd.Timestamp("2024-01-31")] * 2 + [pd.Timestamp("2024-02-29")] * 2,
            "symbol": ["600519.SH", "000001.SZ"] * 2,
            "prediction": [1.0, 0.9, 1.0, 0.9],
            "forward": [0.0, 0.0, 0.0, 0.0],
            "weight": [1.0, 0.0, 0.5, 0.5],
        }
    )

    _, turnover = portfolio_returns(frame, count=2, weight="weight")

    assert turnover.iloc[-1] == pytest.approx(0.5)  # 0.5 的仓位换手 = 0.5×(0.5+0.5)
