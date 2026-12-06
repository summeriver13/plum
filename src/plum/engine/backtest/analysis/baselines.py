"""对照组：判断模型读数是不是只骑了小市值 beta。

每个排序研究都要和这几条腿比：全池等权（不选股）、最小市值分位（小市值 beta）、同分位中位与
截尾（收益是不是靠少数极端票）、多头腿净收益、空头腿与多空价差（**仅理论，不可空**：券源跟
不上高换手、数百只票的组合，研究口径只报多头腿）。跑不过全池等权就说明模型没干什么事。
"""

from __future__ import annotations

import math

import pandas as pd

from ._stats import t_stat_of_mean
from .rank_model import DEFAULT_QUANTILE, net_returns, selection_returns

DEFAULT_PERIODS_PER_YEAR = 12.0
EXCESS_COLUMNS = ("年化", "超额年化", "TE", "IR", "超额t")


def annualized(returns: pd.Series, periods_per_year: float = DEFAULT_PERIODS_PER_YEAR) -> float:
    """几何年化：``(1+r).prod() ** (每年期数 / 期数) - 1``。

    每年期数由调用方给，日/周/月/季都走这一个式子——写死 12 会让季频读数差三倍。
    """
    count = len(returns)
    if count < 1 or periods_per_year <= 0.0:
        return 0.0
    growth = float((1.0 + returns).prod())
    if growth <= 0.0:
        return -1.0
    return growth ** (periods_per_year / count) - 1.0


def annualize(returns: pd.Series) -> float:
    """逐期收益按每年 12 期折年（月频研究的默认口径）。"""
    return annualized(returns)


def baselines(
    scores: pd.DataFrame,
    *,
    quantile: float = DEFAULT_QUANTILE,
    count: int | None = None,
    cost_bp: float = 0.0,
) -> dict[str, pd.Series]:
    """同一批分数上的对照组曲线，键名直接进报告。"""
    forward = scores.rename(columns={"ret": "forward"})
    long_net = net_returns(forward, quantile=quantile, count=count, cost_bp=cost_bp)
    short_net = net_returns(
        forward, quantile=quantile, count=count, smallest=True, cost_bp=cost_bp
    )
    label = f"前 {count} 只" if count else f"前 {quantile:.0%}"
    return {
        "全池等权": forward.groupby("datetime")["forward"].mean(),
        "全池中位": forward.groupby("datetime")["forward"].median(),
        "最小市值分位": selection_returns(forward, "size", quantile, smallest=True, count=count),
        f"多头中位（{label}）": selection_returns(
            forward, quantile=quantile, aggregate="median", count=count
        ),
        f"多头截尾 5%（{label}）": selection_returns(
            forward, quantile=quantile, aggregate="trimmed", count=count
        ),
        "多头腿（扣成本）": long_net,
        "空头腿（扣成本，理论，不可空）": short_net,
        "多空（逐腿扣成本，理论，不可空）": long_net - short_net,
    }


def pool_net(forward: pd.DataFrame, *, cost_bp: float = 0.0) -> pd.Series:
    """全池等权（不选股）按名单变化扣同口径成本：只换不调，持仓内不调平。

    超额的基准必须同样扣费，否则「换手几乎为零的基准」等于免费午餐，超额会被冤枉。
    """
    previous: dict[str, float] = {}
    values: dict[pd.Timestamp, float] = {}
    for day, part in forward.groupby("datetime", sort=True):
        shares = dict.fromkeys((str(name) for name in part["symbol"]), 1.0 / max(len(part), 1))
        if previous:
            names = set(shares) | set(previous)
            moved = sum(abs(shares.get(name, 0.0) - previous.get(name, 0.0)) for name in names)
            turnover = moved / 2.0
        else:
            turnover = 1.0
        values[pd.Timestamp(str(day))] = float(part["forward"].mean()) - turnover * cost_bp / 1e4
        previous = shares
    return pd.Series(values, name="全池等权（扣成本）")


def excess_table(
    curves: dict[str, pd.Series],
    benchmark: str = "全池等权",
    *,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
) -> pd.DataFrame:
    """各曲线相对基准的超额族：年化、超额年化、TE、IR、超额 t。

    年化是几何；超额年化是算术（``mean(r-b) × 每年期数``），这样 IR = 超额年化 / TE
    自洽。TE 用逐期超额的标准差 × √每年期数，t 值用每期口径（与账本闸门同一个数）。
    索引是曲线名；只按基准与曲线共有的期数算，缺一期的曲线不会被静默补零。
    """
    if benchmark not in curves:
        raise KeyError(f"没有基准曲线 {benchmark}：可选 {sorted(curves)}")
    base = curves[benchmark].dropna()
    rows: dict[str, dict[str, float]] = {}
    for name, curve in curves.items():
        joined = pd.concat({"s": curve, "b": base}, axis=1, join="inner").dropna()
        if len(joined) < 2:
            rows[name] = dict.fromkeys(EXCESS_COLUMNS, float("nan"))
            continue
        excess = joined["s"] - joined["b"]
        te = float(excess.std(ddof=1)) * math.sqrt(periods_per_year)
        excess_annual = float(excess.mean()) * periods_per_year
        rows[name] = {
            "年化": annualized(joined["s"], periods_per_year),
            "超额年化": excess_annual,
            "TE": te,
            "IR": excess_annual / te if te > 0.0 else float("nan"),
            "超额t": _t_or_nan(excess),
        }
    return pd.DataFrame(rows).T.reindex(columns=list(EXCESS_COLUMNS))


def _t_or_nan(excess: pd.Series) -> float:
    """逐期超额的 t 值；超额无波动（常数）时 t 无定义，返回 NaN 而不是炸掉。"""
    try:
        return t_stat_of_mean([float(value) for value in excess.to_numpy()])
    except ValueError:
        return float("nan")
