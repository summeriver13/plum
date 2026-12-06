"""目标权重流的口径测试：防前视、复权、漂移换手、现金余量、缺价结算。"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from plum.engine.backtest.analysis.weights import run_weights


def bars(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["datetime", "symbol", "close"])


def targets(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["datetime", "symbol", "weight"])


def test_weights_do_not_see_the_decision_day_return() -> None:
    """t 日权重只作用于 t 之后的收益：day1 才建仓，day0→day1 的翻倍一分不算。"""
    prices = bars(
        [("2020-01-01", "A", 100.0), ("2020-01-02", "A", 200.0), ("2020-01-03", "A", 200.0)]
    )
    plan = targets([("2020-01-02", "A", 1.0), ("2020-01-03", "A", 1.0)])

    run = run_weights(plan, prices, cost_bp=0.0)

    assert run.periods["gross"].iloc[0] == pytest.approx(0.0)
    assert run.nav.iloc[-1] == pytest.approx(1.0)


def test_turnover_counts_drift_not_only_the_table() -> None:
    """权重表没变，但价格涨了：调仓前实际权重已经漂移，换手不为零。"""
    prices = bars(
        [
            ("2020-01-01", "A", 100.0),
            ("2020-01-01", "B", 100.0),
            ("2020-01-02", "A", 200.0),
            ("2020-01-02", "B", 100.0),
            ("2020-01-03", "A", 200.0),
            ("2020-01-03", "B", 100.0),
            ("2020-01-04", "A", 200.0),
            ("2020-01-04", "B", 100.0),
        ]
    )
    plan = targets(
        [("2020-01-01", "A", 0.5), ("2020-01-01", "B", 0.5),
         ("2020-01-02", "A", 0.5), ("2020-01-02", "B", 0.5),
         ("2020-01-03", "A", 0.5), ("2020-01-03", "B", 0.5),
         ("2020-01-04", "A", 0.5), ("2020-01-04", "B", 0.5)]
    )

    run = run_weights(plan, prices, cost_bp=0.0)

    # 首期建仓 = 0.5×Σ|Δw| = 0.5；二期 A 由 2/3 调回 1/2 → 0.5×(1/6+1/6) = 1/6
    assert run.periods["turnover"].iloc[0] == pytest.approx(0.5)
    assert run.periods["turnover"].iloc[1] == pytest.approx(1.0 / 6.0)
    assert run.periods["turnover"].iloc[2] == pytest.approx(0.0, abs=1e-12)


def test_cash_residual_stays_in_cash() -> None:
    """权重和 0.5 → 一半是现金：收益按一半算，仓位报 0.5。"""
    prices = bars([("2020-01-01", "A", 100.0), ("2020-01-02", "A", 100.0), ("2020-01-03", "A", 100.0)])
    plan = targets([("2020-01-01", "A", 0.5), ("2020-01-02", "A", 0.5), ("2020-01-03", "A", 0.5)])

    run = run_weights(plan, prices, cost_bp=0.0)

    assert run.periods["exposure"].tolist() == pytest.approx([0.5, 0.5])
    assert run.periods["gross"].tolist() == pytest.approx([0.0, 0.0])


def test_missing_price_settles_at_the_last_valid_one() -> None:
    """标的半路没有行情：用最后有效价结算，不出 NaN，也不把持仓当 0。"""
    prices = bars(
        [
            ("2020-01-01", "A", 100.0),
            ("2020-01-01", "B", 10.0),
            ("2020-01-02", "A", 110.0),
            ("2020-01-02", "B", 10.0),
            ("2020-01-03", "B", 10.0),
        ]
    )
    plan = targets([("2020-01-01", "A", 1.0), ("2020-01-02", "A", 1.0), ("2020-01-03", "A", 1.0)])

    run = run_weights(plan, prices, cost_bp=0.0)

    assert not run.nav.isna().any()
    assert run.periods["gross"].tolist() == pytest.approx([0.10, 0.0])
    assert run.nav.iloc[-1] == pytest.approx(1.10)


def test_adj_factor_removes_the_split_jump() -> None:
    """10 拆 2：收盘价腰斩但复权价不动，净值不该跌一半。"""
    prices = pd.DataFrame(
        [("2020-01-01", "A", 100.0, 1.0), ("2020-01-02", "A", 50.0, 2.0)],
        columns=["datetime", "symbol", "close", "adj_factor"],
    )
    plan = targets([("2020-01-01", "A", 1.0), ("2020-01-02", "A", 1.0)])

    run = run_weights(plan, prices, cost_bp=0.0)

    assert run.periods["gross"].iloc[0] == pytest.approx(0.0)


def test_lot_size_rounds_down_and_charges_min_commission() -> None:
    """一手 100 股、每笔最低 5 元：1 万买 33 元的票只能拿 300 股，余钱留现金。"""
    prices = bars([("2020-01-01", "A", 33.0), ("2020-01-02", "A", 33.0)])
    plan = targets([("2020-01-01", "A", 1.0), ("2020-01-02", "A", 1.0)])

    run = run_weights(plan, prices, cost_bp=20.0, capital=10000.0, lot_size=100)

    assert run.periods["exposure"].iloc[0] == pytest.approx(9900.0 / 10000.0)
    assert run.periods["fees_bp"].iloc[0] == pytest.approx(5.099 / 10000.0 * 1e4, rel=1e-3)
    assert run.nav.iloc[-1] == pytest.approx(10000.0 - 5.099, rel=1e-6)


def test_periods_per_year_is_inferred_from_the_calendar() -> None:
    month_ends = pd.date_range("2020-01-31", periods=13, freq="ME")
    prices = pd.DataFrame(
        [{"datetime": when, "symbol": "A", "close": 100.0} for when in month_ends]
    )
    plan = targets([(when.strftime("%Y-%m-%d"), "A", 1.0) for when in month_ends])

    run = run_weights(plan, prices, cost_bp=0.0)

    assert run.stats["每年期数"] == pytest.approx(12.0, abs=0.2)
    forced = run_weights(plan, prices, cost_bp=0.0, periods_per_year=4.0)
    assert forced.stats["每年期数"] == 4.0
    assert forced.stats["年化"] < run.stats["年化"] or math.isclose(run.stats["年化"], 0.0)


def test_benchmark_turns_the_same_run_into_excess() -> None:
    prices = bars([("2020-01-31", "A", 100.0), ("2020-02-29", "A", 102.0), ("2020-03-31", "A", 104.04)])
    plan = targets([("2020-01-31", "A", 0.5), ("2020-02-29", "A", 0.5), ("2020-03-31", "A", 0.5)])
    bench = pd.Series([100.0, 101.0, 102.01], index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]))

    run = run_weights(plan, prices, cost_bp=0.0, benchmark=bench, periods_per_year=12.0)

    # 半仓每期吃 2%（净 1%），基准也涨 1% → 每期超额 0
    assert run.stats["超额年化"] == pytest.approx(0.0, abs=1e-12)
    assert run.stats["TE"] == pytest.approx(0.0, abs=1e-12)
    assert run.stats["年化"] == pytest.approx(1.01**12 - 1.0)

    # 换一条「先平后涨 3%」的基准：超额 +1% 与 −2%，t 值按每期口径算
    swing = pd.Series([100.0, 100.0, 103.0], index=bench.index)
    other = run_weights(plan, prices, cost_bp=0.0, benchmark=swing, periods_per_year=12.0)
    excess = pd.Series([0.01 - 0.0, 0.01 - 0.03])
    assert other.stats["超额年化"] == pytest.approx(float(excess.mean()) * 12.0)
    assert other.stats["TE"] == pytest.approx(float(excess.std(ddof=1)) * math.sqrt(12.0))
    assert other.stats["超额t"] == pytest.approx(-0.005 / (0.021213203435596427 / math.sqrt(2.0)))


def test_weights_are_validated() -> None:
    prices = bars([("2020-01-01", "A", 100.0), ("2020-01-02", "A", 100.0)])
    with pytest.raises(ValueError, match="超过 1"):
        run_weights(targets([("2020-01-01", "A", 1.5), ("2020-01-02", "A", 1.0)]), prices)
    with pytest.raises(ValueError, match="不能为负"):
        run_weights(targets([("2020-01-01", "A", -0.1), ("2020-01-02", "A", 1.0)]), prices)
    with pytest.raises(ValueError, match="至少"):
        run_weights(targets([("2020-01-01", "A", 1.0)]), prices)
    with pytest.raises(ValueError, match="权重表缺少列"):
        run_weights(pd.DataFrame({"datetime": ["2020-01-01"], "weight": [1.0]}), prices)
    with pytest.raises(ValueError, match="行情缺少列"):
        run_weights(
            targets([("2020-01-01", "A", 1.0), ("2020-01-02", "A", 1.0)]),
            pd.DataFrame({"datetime": ["2020-01-01"], "symbol": ["A"]}),
        )
    with pytest.raises(ValueError, match="一个都没有"):
        run_weights(
            targets([("2020-01-01", "Z", 1.0), ("2020-01-02", "Z", 1.0)]),
            prices,
        )
