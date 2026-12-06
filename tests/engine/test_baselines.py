"""对照与超额层的口径测试：年化频率、超额族、扣费基准。"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from plum.engine.backtest.analysis.baselines import (
    annualize,
    annualized,
    excess_table,
    pool_net,
)

def monthly(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2022-01-31", periods=len(values), freq="ME"))


def row_of(table: pd.DataFrame, name: str) -> pd.Series:
    """取一行成 Series：绕开 pandas 的标量联合类型，float() 才过得了类型检查。"""
    return table.loc[[name]].astype("float64").iloc[0]


def test_annualized_takes_periods_per_year() -> None:
    signs = monthly([0.01] * 12)
    assert annualized(signs, 12.0) == pytest.approx(1.01**12 - 1.0)
    # 季频：同样的逐期收益，只有 4 期一年，年化必须按 4 期折
    assert annualized(monthly([0.01] * 4), 4.0) == pytest.approx(1.01**4 - 1.0)
    assert annualize(signs) == pytest.approx(annualized(signs, 12.0))
    assert annualized(pd.Series([0.01]), 12.0) == pytest.approx(1.01**12 - 1.0)


def test_excess_table_matches_hand_calculation() -> None:
    strategy = monthly([0.02, 0.01, 0.03, 0.00, 0.02, -0.01, 0.04, 0.01, 0.02, 0.03, -0.02, 0.01])
    bench = monthly([0.01] * 12)

    table = excess_table({"策略": strategy, "全池等权": bench})
    excess = strategy - bench

    assert float(row_of(table, "策略")["年化"]) == pytest.approx((1.0 + strategy).prod() - 1.0)
    assert float(row_of(table, "策略")["超额年化"]) == pytest.approx(float(excess.mean()) * 12.0)
    assert float(row_of(table, "策略")["TE"]) == pytest.approx(float(excess.std(ddof=1)) * math.sqrt(12.0))
    assert float(row_of(table, "策略")["IR"]) == pytest.approx(
        float(excess.mean()) * 12.0 / (float(excess.std(ddof=1)) * math.sqrt(12.0)))
    assert float(row_of(table, "策略")["超额t"]) == pytest.approx(
        float(excess.mean()) / (float(excess.std(ddof=1)) / math.sqrt(len(excess))))
    assert table.columns.tolist() == ["年化", "超额年化", "TE", "IR", "超额t"]
    # 基准对自己：超额与 TE 都是 0，t 与 IR 无定义 → NaN，不是炸掉
    assert float(row_of(table, "全池等权")["超额年化"]) == pytest.approx(0.0)
    assert float(row_of(table, "全池等权")["TE"]) == pytest.approx(0.0)
    assert math.isnan(float(row_of(table, "全池等权")["IR"]))


def test_excess_table_scales_with_periods_per_year() -> None:
    strategy = monthly([0.03, 0.01, 0.02, 0.04]) 
    bench = monthly([0.01, 0.01, 0.01, 0.01])

    monthly_table = excess_table({"策略": strategy, "全池等权": bench}, periods_per_year=12.0)
    quarterly_table = excess_table({"策略": strategy, "全池等权": bench}, periods_per_year=4.0)

    assert float(row_of(monthly_table, "策略")["年化"]) == pytest.approx((1.0 + strategy).prod() ** 3.0 - 1.0)
    assert float(row_of(quarterly_table, "策略")["年化"]) == pytest.approx((1.0 + strategy).prod() - 1.0)
    assert float(row_of(monthly_table, "策略")["TE"]) == pytest.approx(
        float(row_of(quarterly_table, "策略")["TE"]) * math.sqrt(3.0)
    )


def test_excess_table_uses_only_shared_periods() -> None:
    strategy = monthly([0.02] * 12)
    bench = monthly([0.01] * 12).drop(monthly([0.01] * 12).index[3])

    table = excess_table({"策略": strategy, "全池等权": bench})
    # 基准缺一期 → 只按 11 期算超额，年化仍按 12 期折（期数由各曲线自己的长度定）
    assert float(row_of(table, "策略")["超额年化"]) == pytest.approx(0.01 * 12.0)
    assert float(row_of(table, "策略")["年化"]) == pytest.approx((1.0 + strategy).prod() - 1.0)


def test_excess_table_rejects_unknown_benchmark() -> None:
    with pytest.raises(KeyError):
        excess_table({"策略": monthly([0.01] * 12)}, "全池等权")


def test_pool_net_charges_only_membership_changes() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2022-01-31"] * 4 + ["2022-02-28"] * 4),
            "symbol": ["A", "B", "C", "D"] * 2,
            "forward": [0.01, 0.02, 0.03, 0.04] * 2,
        }
    )

    net = pool_net(frame, cost_bp=20.0)

    # 首期建仓换手记 1 → 扣 20bp；第二期名单不变 → 一分不扣
    assert net.iloc[0] == pytest.approx(0.025 - 0.002)
    assert net.iloc[1] == pytest.approx(0.025)
