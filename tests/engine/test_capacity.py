"""容量口径测试：小资金不受限、大资金被参与率卡住、冲击随资金上升。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plum.engine.backtest.analysis.rank_model import net_returns
from plum.engine.backtest.analysis.capacity import (
    capacity_curve,
    capacity_table,
    trailing_amount,
)

DAYS = 40
SYMBOLS = 10
AMOUNT = 1e8


def _bars(days: int = DAYS, amount: float = AMOUNT) -> pd.DataFrame:
    """成交额逐日放大：用来验证 ADV 只回首不看前。"""
    rows = []
    for index in range(SYMBOLS):
        for step, day in enumerate(pd.bdate_range("2021-01-01", periods=days)):
            rows.append(
                {"datetime": day, "symbol": f"S{index:02d}", "amount": amount * (step + 1)}
            )
    return pd.DataFrame(rows)


def _scored(days: int = DAYS) -> pd.DataFrame:
    dates = pd.bdate_range("2021-01-01", periods=days)[12::8]  # 跳过 ADV 暖机窗口
    rows = []
    for step, day in enumerate(dates):
        for index in range(SYMBOLS):
            rows.append(
                {
                    "datetime": day,
                    "symbol": f"S{index:02d}",
                    "prediction": float(index) + 0.01 * step,
                    "forward": 0.02 if index >= SYMBOLS - 2 else -0.01,
                }
            )
    return pd.DataFrame(rows)


def test_trailing_amount_looks_backwards_only() -> None:
    adv = trailing_amount(_bars(), window=5)
    series = adv.loc[adv["symbol"] == "S00", "adv"].to_numpy()

    assert series[4] == pytest.approx(AMOUNT * 3.0)  # 1..5 日均值
    assert series[-1] == pytest.approx(AMOUNT * 38.0)  # 只有最近 5 天（36..40 的均值）
    assert np.isnan(series[3])  # 不足 min_periods


def test_small_capital_is_not_limited_and_hits_the_fixed_cost() -> None:
    curve = capacity_curve(_scored(), trailing_amount(_bars()), 1e5, cost_bp=20.0)

    assert curve["exposure"].min() == pytest.approx(1.0)
    assert curve["participation"].max() < 0.01
    assert curve["impact"].max() < 1e-3
    assert curve["turnover"].iloc[0] == pytest.approx(1.0)
    assert curve["turnover"].iloc[1:].max() == pytest.approx(0.0)  # 成分不变就不换手
    assert curve["impact"].iloc[1:].max() == pytest.approx(0.0)  # 不清仓就不付冲击


def test_large_capital_is_capped_at_the_participation_limit() -> None:
    curve = capacity_curve(_scored(), trailing_amount(_bars()), 1e13, participation=0.1)

    assert curve["exposure"].max() < 1e-3
    assert curve["participation"].max() == pytest.approx(0.1, rel=0.05)


def test_impact_and_cost_drag_grow_with_capital() -> None:
    adv = trailing_amount(_bars())
    scored = _scored()
    small = capacity_curve(scored, adv, 1e8, cost_bp=20.0)
    large = capacity_curve(scored, adv, 1e11, cost_bp=20.0)

    # 单笔冲击随资金上升，组合层冲击反而下降——大资金自动变成了持币
    assert large["impact_bp"].mean() > small["impact_bp"].mean()
    assert large["impact"].mean() < small["impact"].mean()
    assert large["exposure"].mean() < small["exposure"].mean()


def test_missing_adv_leaves_the_slot_in_cash() -> None:
    adv = trailing_amount(_bars())
    adv = adv.loc[adv["symbol"] != f"S{SYMBOLS - 1:02d}"]

    curve = capacity_curve(_scored(), adv, 1e7)

    assert curve["exposure"].iloc[-1] == pytest.approx(0.5)


def test_table_reports_one_row_per_capital() -> None:
    table = capacity_table(_scored(), trailing_amount(_bars()), (1e7, 1e10))

    assert list(table.index) == ["0亿", "100亿"]
    nets = table["年化净"].to_numpy(dtype="float64")
    assert nets[0] > nets[-1]


def test_tiny_capital_matches_the_paper_curve() -> None:
    scored = _scored()
    curve = capacity_curve(scored, trailing_amount(_bars()), 1e5, cost_bp=20.0)
    paper = net_returns(scored, quantile=0.2, cost_bp=20.0)

    assert (curve["net"] - paper).abs().max() < 5e-4


def test_missing_adv_everywhere_is_rejected() -> None:
    adv = trailing_amount(_bars()).assign(adv=float("nan"))

    with pytest.raises(ValueError, match="ADV 全缺"):
        capacity_curve(_scored(), adv, 1e7)


def test_bad_arguments_are_rejected() -> None:
    adv = trailing_amount(_bars())

    with pytest.raises(ValueError, match="窗口至少"):
        trailing_amount(_bars(), window=0)
    with pytest.raises(ValueError, match="资金必须为正"):
        capacity_curve(_scored(), adv, 0.0)
    with pytest.raises(ValueError, match="参与率上限"):
        capacity_curve(_scored(), adv, 1e8, participation=0.0)
