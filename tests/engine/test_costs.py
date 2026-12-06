"""小资金成交成本的口径测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.costs import (
    CostModel,
    lot_shares,
    small_capital_curve,
    small_capital_table,
)


def test_order_cost_charges_the_minimum_commission() -> None:
    """小单的费用由 5 元最低佣金主导：1000 元的买单收 5 元（50bp），不是万 2.5。"""
    model = CostModel()

    assert model.order_cost(1000.0, sell=False) == pytest.approx(5.0 + 0.01)
    assert model.order_cost(1000.0, sell=True) == pytest.approx(5.0 + 0.5 + 0.01)
    # 大单回到费率口径：100 万的买单 = max(5, 250) + 10 元过户费
    assert model.order_cost(1e6, sell=False) == pytest.approx(250.0 + 10.0)
    assert model.order_cost(0.0, sell=True) == 0.0


def test_lot_shares_rounds_down_to_whole_lots() -> None:
    assert lot_shares(2500.0, 11.8) == 200  # 2 手，留 140 元现金
    assert lot_shares(1000.0, 11.8) == 0  # 一手 1180，买不起
    assert lot_shares(0.0, 11.8) == 0
    assert lot_shares(2500.0, 0.0) == 0


def _prices(levels: list[float], dates: list[pd.Timestamp], drift: float = 0.02) -> pd.DataFrame:
    symbols = [f"S{index}" for index in range(len(levels))]
    return pd.DataFrame(
        [
            {"datetime": day, "symbol": symbol, "close": levels[index] * (1.0 + drift * month)}
            for month, day in enumerate(dates)
            for index, symbol in enumerate(symbols)
        ]
    )


def _scored(dates: list[pd.Timestamp], count: int, *, flip: bool = False) -> pd.DataFrame:
    symbols = [f"S{index}" for index in range(count)]
    rows = []
    for month, day in enumerate(dates):
        for index, symbol in enumerate(symbols):
            score = float(count - index) if (month == 0 or not flip) else float(index)
            rows.append(
                {
                    "datetime": day,
                    "symbol": symbol,
                    "prediction": score,
                    "forward": 0.01 * ((index % 3) - 1),
                }
            )
    return pd.DataFrame(rows)


def test_curve_builds_whole_lots_and_holds_cash() -> None:
    """5000 元持 5 只：每只目标 1000 元，买整手，剩下的钱留现金。"""
    dates = [pd.Timestamp("2024-01-31")]
    scored = _scored(dates, 5)
    prices = _prices([5.0, 10.0, 4.0, 6.0, 8.0], dates)

    curve = small_capital_curve(scored, prices, 6000.0, count=5)

    assert float(curve["orders"].iloc[0]) == 5.0  # 每只一笔，全部买得起一手
    assert float(curve["lots"].iloc[0]) == pytest.approx((2 + 1 + 2 + 1 + 1) / 5)
    assert float(curve["exposure"].iloc[0]) < 1.0  # 整手剩下的现金
    assert float(curve["fees"].iloc[0]) == pytest.approx(5 * 5.01, abs=0.02)
    assert float(curve["dropped"].iloc[0]) == 0.0


def test_holding_unchanged_costs_nothing() -> None:
    """只换不调：名单不变、也没人进出，就不该付一分钱。"""
    dates = [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29"), pd.Timestamp("2024-03-29")]
    scored = _scored(dates, 5)
    prices = _prices([5.0, 10.0, 4.0, 6.0, 8.0], dates)

    curve = small_capital_curve(scored, prices, 6000.0, count=5)

    assert float(curve["fees"].iloc[0]) > 0.0
    assert float(curve["fees"].iloc[1]) == 0.0
    assert float(curve["fees"].iloc[2]) == 0.0
    assert float(curve["orders"].iloc[1]) == 0.0
    assert curve["net"].iloc[1] == pytest.approx(curve["gross"].iloc[1])


def test_switching_names_pays_stamp_duty_on_the_sell() -> None:
    """换一批票：卖出 5 笔收印花税，买入 5 笔只收佣金。"""
    dates = [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    scored = _scored(dates, 10, flip=True)
    prices = _prices([5.0] * 10, dates)

    curve = small_capital_curve(scored, prices, 6000.0, count=5)

    # 买入 5 笔各 5.01 元；卖出 5 笔各 5.51 元（多 0.5 元印花税）
    assert float(curve["orders"].iloc[1]) == 10.0
    assert float(curve["fees"].iloc[1]) == pytest.approx(5 * 5.01 + 5 * 5.51, abs=0.05)


def test_fees_scale_down_with_capital() -> None:
    """同一批票：钱越多笔均金额越大，最低佣金摊得越薄。"""
    dates = [pd.Timestamp("2024-01-31")]
    scored = _scored(dates, 5)
    prices = _prices([5.0, 10.0, 4.0, 6.0, 8.0], dates)

    table = small_capital_table(scored, prices, (5000.0, 500000.0), count=5)

    small = table["月均费用bp"].to_numpy(dtype="float64")
    assert small[0] > small[1] * 10.0


def test_missing_prices_raise() -> None:
    dates = [pd.Timestamp("2024-01-31")]
    scored = _scored(dates, 5)
    blind = _prices([5.0, 10.0, 4.0, 6.0, 8.0], dates).assign(close=np.nan)

    with pytest.raises(ValueError, match="收盘价全缺"):
        small_capital_curve(scored, blind, 1e5, count=5)
    with pytest.raises(ValueError, match="资金必须为正"):
        small_capital_curve(scored, blind, 0.0, count=5)
