"""目标权重流：任意 (datetime, symbol, weight) 表格 × 行情 → 净值、换手、成本、回撤。

为什么单独一层：``rank_model`` 吃的是已经算好的 forward 收益（标签），``costs.small_capital_curve``
吃的是「预测 + 分位」的横截面选股；两者都不能直接评估一张目标权重表。事件驱动、ETF 逆波动、
跨资产配置产出的都是这样的表，所以把「权重 × 价格 → 逐期净收益」独立成这一层，股票日线与
ETF 日线走同一个入口。

四条口径：

- **防前视**：t 日的权重只用 t 日收盘价定价，收益算到下一个调仓日——决策日之前的涨跌一分不算；
- **复权**：有 adj_factor 时一律用 close × adj_factor 定价与算收益，否则除权日会出假跌，
  分红也不进净值；
- **缺价**：取价日没有行情就用最后一个有效价（停牌、退市同一种处理），期末仍缺价按最后有效价
  结算，绝不留 NaN；从头到尾没有价格的标的买不进，那部分权重落成现金；
- **换手**：0.5 × Σ|目标权重 − 调仓前实际权重|，实际权重由持仓漂移而来，所以「权重表没变但
  价格涨了」也算换手。成本按这个换手扣（bp 口径），或者给 capital 就走 CostModel：
  整手取整 + 每笔最低佣金。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from ._stats import t_stat_of_mean
from .baselines import annualized, excess_table
from .costs import CostModel

WEIGHT_COLUMNS = ("datetime", "symbol", "weight")
PRICE_COLUMNS = ("datetime", "symbol", "close")
DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class WeightRun:
    """一次目标权重评估的结果。

    ``nav`` 按价格日历逐日盯市（首点是起始资金），``periods`` 逐期一行（索引是期初
    调仓日，列为 gross/fees_bp/net/turnover/exposure/nav），``stats`` 是标量汇总
    （相对基准的超额族只在给了 benchmark 时才有）。
    """

    nav: pd.Series
    periods: pd.DataFrame
    stats: dict[str, float]


def run_weights(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    cost_bp: float = 20.0,
    capital: float | None = None,
    lot_size: int = 0,
    benchmark: pd.Series | None = None,
    periods_per_year: float | None = None,
) -> WeightRun:
    """按目标权重表算逐期净值、换手、费用与回撤。

    ``weights`` 每个 datetime 是一个调仓日，当天各行权重之和可小于 1（余量为现金），
    不可大于 1（不加杠杆），不可为负（只做多）。``lot_size=0`` 时持仓可拆碎、成本按
    bp 扣；给 ``capital`` 与 ``lot_size``（A 股一手 100 股）则按整手买入、费用走
    ``CostModel`` 的逐笔口径。满仓时费用会让现金小幅为负——那只是费用直接从净值扣的
    记账方式，不是借钱。``periods_per_year`` 不给就按首末调仓日的日历年跨度推断，
    日频会自动落回约 250 期/年。首期建仓按 ``0.5 × Σ|Δw|`` 记 0.5（建仓是一边成交），
    不按 ``rank_model`` 的「首期记 1」——那是 2 倍的一边成本。
    """
    frame = _clean_weights(weights)
    dates = pd.DatetimeIndex(sorted(frame["datetime"].unique()))
    if len(dates) < 2:
        raise ValueError(f"至少要两个调仓日才算得出收益：{len(dates)}")
    wide = _fill_prices(_price_matrix(prices, frame["symbol"].unique()), dates)
    yearly = float(periods_per_year) if periods_per_year is not None else _periods_per_year(dates)
    if capital is not None and capital <= 0.0:
        raise ValueError(f"资金必须为正：{capital}")
    plan_by_day = {
        pd.Timestamp(str(day)): dict(
            zip(part["symbol"].astype(str), part["weight"].astype(float), strict=True)
        )
        for day, part in frame.groupby("datetime", sort=True)
    }
    stamps = pd.DatetimeIndex(wide.index)
    spans = [
        stamps[(stamps > dates[index]) & (stamps <= dates[index + 1])]
        for index in range(len(dates) - 1)
    ]
    fee_model = CostModel()
    lots: dict[str, float] = {}
    start = float(capital) if capital is not None else 1.0
    cash = start
    nav: dict[pd.Timestamp, float] = {dates[0]: start}
    rows: list[dict[str, float]] = []
    for index in range(len(dates) - 1):
        day, following = dates[index], dates[index + 1]
        here, later = _row(wide, day), _row(wide, following)
        held: dict[str, float] = {}
        for name, shares in lots.items():
            price = _as_price(here.get(name))
            if price is not None:
                held[name] = shares * price
        nav_before = cash + sum(held.values())
        if nav_before <= 0.0:
            raise ValueError(f"{day} 净值归零，权重表或行情有问题")
        drift = {name: value / nav_before for name, value in held.items()}
        plan = plan_by_day[day]
        names = set(plan) | set(drift)
        turnover = sum(abs(plan.get(name, 0.0) - drift.get(name, 0.0)) for name in names) / 2.0
        fees = 0.0
        invested = 0.0
        fresh: dict[str, float] = {}
        for name, weight in plan.items():
            price = _as_price(here.get(name))
            if price is None:
                continue
            value = weight * nav_before
            shares = float(int(value // (price * lot_size)) * lot_size) if lot_size > 0 else value / price
            delta = shares * price - lots.get(name, 0.0) * price
            fees += _fee(fee_model, delta, lot_size=lot_size, cost_bp=cost_bp)
            invested += shares * price
            fresh[name] = shares
        for name, shares in lots.items():
            price = _as_price(here.get(name))
            if name in plan or price is None:
                continue
            fees += _fee(fee_model, -shares * price, lot_size=lot_size, cost_bp=cost_bp)
        cash_before = nav_before - invested
        cash = cash_before - fees
        lots = fresh
        value_then = sum(shares * _price(later, name, here) for name, shares in lots.items())
        gross = (value_then + cash_before) / nav_before - 1.0
        net = (value_then + cash) / nav_before - 1.0
        rows.append(
            {
                "gross": gross,
                "fees_bp": fees / nav_before * 1e4,
                "net": net,
                "turnover": turnover,
                "exposure": invested / nav_before,
                "nav": nav_before * (1.0 + net),
            }
        )
        nav[following] = nav_before * (1.0 + net)
        nav.update(_marks(wide, spans[index], lots, cash))
    periods = pd.DataFrame(rows, index=dates[:-1])
    curve = pd.Series(nav, name="nav").sort_index()
    base = None if benchmark is None else _benchmark_returns(benchmark, dates)
    return WeightRun(nav=curve, periods=periods, stats=_stats(periods, curve, yearly, base))


def _marks(
    wide: pd.DataFrame,
    stamps: pd.DatetimeIndex,
    lots: dict[str, float],
    cash: float,
) -> dict[pd.Timestamp, float]:
    """期内逐日盯市：回撤要看得见月内的坑，只在调仓日采点会把坑压平。

    取不到的价（从未有过行情）直接跳过这个采点，不写坏净值；停牌与退市已经靠
    价格矩阵的向前填充沿用最后有效价。
    """
    if stamps.empty:
        return {}
    if not lots:
        return {stamp: cash for stamp in stamps}
    names = list(lots)
    prices = wide.reindex(columns=names).loc[stamps].to_numpy(dtype="float64")
    shares = np.array([lots[name] for name in names], dtype="float64")
    values = prices @ shares
    return {
        stamp: cash + float(value)
        for stamp, value in zip(stamps, values, strict=True)
        if np.isfinite(value)
    }


def _clean_weights(weights: pd.DataFrame) -> pd.DataFrame:
    """校验并归一权重表：非负、每期之和 ≤ 1、不给杠杆。"""
    missing = [name for name in WEIGHT_COLUMNS if name not in weights.columns]
    if missing:
        raise ValueError(f"权重表缺少列：{missing}")
    clean = weights.loc[:, list(WEIGHT_COLUMNS)].dropna().copy()
    clean["datetime"] = pd.to_datetime(clean["datetime"])
    clean["symbol"] = clean["symbol"].astype(str)
    clean["weight"] = clean["weight"].astype("float64")
    if clean.empty:
        raise ValueError("权重表是空的")
    if (clean["weight"] < 0.0).any():
        raise ValueError("目标权重不能为负：只做多")
    total = clean.groupby("datetime")["weight"].sum()
    if (total > 1.0 + 1e-9).any():
        raise ValueError(f"目标权重之和超过 1（不加杠杆）：{float(total.max()):.4f}")
    return clean


def _price_matrix(prices: pd.DataFrame, symbols: np.ndarray) -> pd.DataFrame:
    """(日期 × 标的) 的复权价矩阵：有 adj_factor 就乘上，没有就按收盘价。"""
    missing = [name for name in PRICE_COLUMNS if name not in prices.columns]
    if missing:
        raise ValueError(f"行情缺少列：{missing}")
    keep = ["datetime", "symbol", "close"] + (
        ["adj_factor"] if "adj_factor" in prices.columns else []
    )
    frame = prices.loc[prices["symbol"].astype(str).isin(set(symbols.astype(str))), keep].copy()
    if frame.empty:
        raise ValueError("权重表里的标的在行情里一个都没有")
    price = frame["close"].astype("float64")
    if "adj_factor" in frame.columns:
        price = price * frame["adj_factor"].astype("float64").fillna(1.0)
    frame = frame.assign(price=price)
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["symbol"] = frame["symbol"].astype(str)
    return frame.pivot_table(index="datetime", columns="symbol", values="price", aggfunc="last")


def _fill_prices(wide: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """把调仓日并进价格日历再向前填充：停牌与退市期间都沿用最后一个有效价。"""
    return wide.sort_index().reindex(wide.index.union(dates)).ffill()


def _row(wide: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """某一天的复权价；缺价已向前填充，整行皆缺说明行情覆盖不到这一天。"""
    row = wide.loc[[day]].iloc[0]
    if not bool(row.notna().any()):
        raise ValueError(f"{day} 没有任何行情，无法定价")
    return row


def _as_price(value: object) -> float | None:
    """把取价结果变成可用于计算的数：缺失、非数、非正一律当「没有价」。"""
    try:
        number = float(cast(Any, value))
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and number > 0.0 else None


def _price(later: pd.Series, name: str, here: pd.Series) -> float:
    """期末取价：优先期末价，缺则回退到起期的最后有效价，绝不留 NaN。"""
    price = _as_price(later.get(name))
    if price is not None:
        return price
    fallback = _as_price(here.get(name))
    return fallback if fallback is not None else 0.0


def _fee(model: CostModel, notional: float, *, lot_size: int, cost_bp: float) -> float:
    """一笔调仓的费用：整手口径走逐笔收费（负成交额=卖出），否则按 bp 双边摊。"""
    if notional == 0.0:
        return 0.0
    if lot_size > 0:
        return model.order_cost(abs(notional), sell=notional < 0.0)
    return abs(notional) * cost_bp / 2.0 / 1e4


def _periods_per_year(dates: pd.DatetimeIndex) -> float:
    """按首末调仓日的日历跨度推断每年期数；日频因此落回约 250 期/年，不被周末带偏。"""
    span = (dates[-1] - dates[0]).days
    if span <= 0:
        raise ValueError("调仓日必须互不相同")
    return (len(dates) - 1) / (span / DAYS_PER_YEAR)


def _benchmark_returns(benchmark: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """把基准曲线折成与策略同期的逐期收益：按调仓日取价，缺价向前填充。"""
    curve = benchmark.astype("float64").dropna().sort_index()
    if curve.empty:
        raise ValueError("基准曲线是空的")
    values = curve.reindex(curve.index.union(dates)).ffill().reindex(dates)
    if values.isna().any():
        raise ValueError("基准曲线覆盖不到调仓日")
    returns = values.to_numpy()[1:] / values.to_numpy()[:-1] - 1.0
    return pd.Series(returns, index=dates[:-1], name="基准")


def _stats(
    periods: pd.DataFrame,
    curve: pd.Series,
    yearly: float,
    benchmark: pd.Series | None,
) -> dict[str, float]:
    """标量汇总：绝对读数，给了基准再加超额族（超额只在这里算一次）。"""
    net = periods["net"]
    deviation = float(net.std(ddof=1))
    stats = {
        "期数": float(len(net)),
        "每年期数": yearly,
        "年化": annualized(net, yearly),
        "t值": _t_or_nan(net),
        "Sharpe": float(net.mean() / deviation * np.sqrt(yearly)) if deviation > 0.0 else 0.0,
        "最大回撤": float((curve / curve.cummax() - 1.0).min()),
        "平均换手": float(periods["turnover"].mean()),
        "平均仓位": float(periods["exposure"].mean()),
        "年化费用bp": float(periods["fees_bp"].mean() * yearly),
    }
    if benchmark is not None:
        table = excess_table({"策略（净）": net, "基准": benchmark}, "基准", periods_per_year=yearly)
        picked = table.loc[["策略（净）"]].iloc[0]
        stats.update({name: float(picked[name]) for name in ("超额年化", "TE", "IR", "超额t")})
    return stats


def _t_or_nan(net: pd.Series) -> float:
    """逐期净收益的 t 值；方差为零时 t 无定义，返回 NaN 而不是炸掉。"""
    try:
        return t_stat_of_mean([float(value) for value in net.to_numpy()])
    except ValueError:
        return float("nan")