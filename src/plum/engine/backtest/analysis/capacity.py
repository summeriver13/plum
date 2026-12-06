"""容量与冲击成本：给组合加一条「能装多少钱」的约束。

为什么必须有：持仓上千只票的等权组合，任何收益读数都建立在「每只票想买多少买多少」上。
真实约束两条：

- **装不下**：单票一次成交最多吃掉 ADV 的 ``participation`` 份额（默认 10%），买不进的部分留
  现金，组合实际仓位低于 100%；
- **冲击成本**：按平方根律，一笔成交的冲击 ≈ ``k·σ·√(成交额/ADV)``（σ 取日波动 2%），只收在
  真正成交的那部分上——持仓不动不付冲击。

ADV 用决策日及之前 ``window`` 个交易日的日均成交额，不碰未来；单票缺 ADV 记作买不进（留现金）。
退出假设一次卖完（每只票只占组合千分之一，远低于参与率上限），卖不掉的次日续卖不在模型里。
仓位跨期不随涨跌漂移，等权目标用当期名单数重算——这两条都是简化，读数偏乐观。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .rank_model import DEFAULT_QUANTILE, top_quantile_rows

DEFAULT_WINDOW = 20
MIN_WINDOW = 10
DEFAULT_PARTICIPATION = 0.1
DEFAULT_SIGMA = 0.02
DEFAULT_IMPACT_K = 1.0
DEFAULT_CAPITAL: tuple[float, ...] = (1e8, 1e9, 3e9, 1e10, 3e10, 1e11)
YI = 1e8


def trailing_amount(bars: pd.DataFrame, window: int = DEFAULT_WINDOW) -> pd.DataFrame:
    """每 (datetime, symbol) 的过去 window 日日均成交额，只用当日及以前。"""
    if window < 1:
        raise ValueError(f"窗口至少 1 个交易日：{window}")
    frame = bars[["datetime", "symbol", "amount"]].sort_values(["symbol", "datetime"])
    frame = frame.reset_index(drop=True)
    adv = (
        frame.groupby("symbol", sort=False)["amount"]
        .rolling(window, min_periods=min(window, MIN_WINDOW))
        .mean()
        .reset_index(level=0, drop=True)
    )
    return frame.assign(adv=adv).loc[:, ["datetime", "symbol", "adv"]]


def capacity_curve(
    scored: pd.DataFrame,
    adv: pd.DataFrame,
    capital: float,
    *,
    quantile: float = DEFAULT_QUANTILE,
    cost_bp: float = 0.0,
    count: int | None = None,
    participation: float = DEFAULT_PARTICIPATION,
    sigma: float = DEFAULT_SIGMA,
    impact_k: float = DEFAULT_IMPACT_K,
) -> pd.DataFrame:
    """给定资金，逐期算毛收益、固定成本、冲击成本、净收益与实际仓位。"""
    if capital <= 0.0:
        raise ValueError(f"资金必须为正：{capital}")
    if not 0.0 < participation <= 1.0:
        raise ValueError(f"参与率上限须在 0~1 之间：{participation}")
    held = top_quantile_rows(scored, quantile=quantile, count=count).merge(
        adv, on=["datetime", "symbol"], how="left"
    )
    if held["adv"].isna().all():  # 全缺等于没有行情，不该静默变成持币
        raise ValueError("ADV 全缺：先确认行情覆盖是否完整")
    rows: list[dict[str, object]] = []
    previous: dict[str, tuple[float, float]] = {}
    for day, part in held.groupby("datetime", sort=True):
        row, positions = _period(part, capital, previous, cost_bp, participation, sigma, impact_k)
        previous = positions
        rows.append({"datetime": pd.Timestamp(str(day)), **row})
    return pd.DataFrame(rows).set_index("datetime")


def capacity_table(
    scored: pd.DataFrame,
    adv: pd.DataFrame,
    capitals: Sequence[float] = DEFAULT_CAPITAL,
    *,
    quantile: float = DEFAULT_QUANTILE,
    cost_bp: float = 0.0,
    participation: float = DEFAULT_PARTICIPATION,
    sigma: float = DEFAULT_SIGMA,
    impact_k: float = DEFAULT_IMPACT_K,
    count: int | None = None,
) -> pd.DataFrame:
    """容量表：资金每上一个量级的年化、仓位与冲击成本。"""
    rows = {}
    for capital in capitals:
        curve = capacity_curve(
            scored,
            adv,
            capital,
            quantile=quantile,
            cost_bp=cost_bp,
            participation=participation,
            sigma=sigma,
            impact_k=impact_k,
            count=count,
        )
        rows[f"{capital / YI:.0f}亿"] = {
            "年化毛": _annual(curve["gross"]),
            "年化净": _annual(curve["net"]),
            "平均仓位": float(curve["exposure"].mean()),
            "平均参与率": float(curve["participation"].mean()),
            "单笔冲击bp": float(curve["impact_bp"].mean()),
        }
    return pd.DataFrame(rows).T


def _period(
    part: pd.DataFrame,
    capital: float,
    previous: dict[str, tuple[float, float]],
    cost_bp: float,
    participation: float,
    sigma: float,
    impact_k: float,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    """一期的成交与收益；previous 存上期每只票的持仓（元）与当时的 ADV。"""
    target = capital / len(part)
    symbols = [str(name) for name in part["symbol"]]
    amount = part["adv"].fillna(0.0).to_numpy(dtype="float64")
    forward = part["forward"].to_numpy(dtype="float64")
    positions = np.zeros(len(part))
    steps = np.zeros(len(part))
    state: dict[str, tuple[float, float]] = {}
    for index, symbol in enumerate(symbols):
        held = previous.get(symbol, (0.0, 0.0))[0]
        room = participation * amount[index]
        wanted = min(target, room) if amount[index] > 0.0 else held
        positions[index] = wanted
        steps[index] = abs(wanted - held)
        state[symbol] = (wanted, amount[index])
    exits = [
        (held, amount)
        for symbol, (held, amount) in previous.items()
        if symbol not in set(symbols)
    ]
    exit_steps = np.array([held for held, _ in exits], dtype="float64")
    exit_amount = np.array([amount for _, amount in exits], dtype="float64")
    orders = np.concatenate([steps, exit_steps])
    volumes = np.concatenate([amount, exit_amount])
    traded = float(orders.sum()) / capital
    impact = _impact(orders, volumes, capital, sigma, impact_k)
    gross = float((positions / capital) @ forward)
    turnover = traded if not previous else 0.5 * traded  # 首期与 rank_model 同口径记满额
    return {
        "gross": gross,
        "base": turnover * cost_bp / 1e4,
        "impact": impact,
        "impact_bp": impact / traded * 1e4 if traded > 0.0 else 0.0,
        "exposure": float(positions.sum() / capital),
        "participation": _mean_share(orders, volumes),
        "turnover": turnover,
        "net": gross - turnover * cost_bp / 1e4 - impact,
    }, state


def _impact(
    orders: np.ndarray, volumes: np.ndarray, capital: float, sigma: float, impact_k: float
) -> float:
    """平方根律：一笔成交的冲击 = k·σ·√(成交额/ADV)，按净值折算。"""
    share = np.divide(orders, volumes, out=np.zeros_like(orders), where=volumes > 0.0)
    one_way = impact_k * sigma * np.sqrt(share)
    return float((orders * one_way).sum() / capital)


def _mean_share(orders: np.ndarray, volumes: np.ndarray) -> float:
    """成交额加权的参与率，不成交的票不稀释读数。"""
    total = float(orders.sum())
    if total <= 0.0:
        return 0.0
    share = np.divide(orders, volumes, out=np.zeros_like(orders), where=volumes > 0.0)
    return float((orders * share).sum() / total)


def _annual(returns: pd.Series) -> float:
    years = max(len(returns) / 12.0, 1e-9)
    return float((1.0 + returns).prod() ** (1.0 / years) - 1.0)
