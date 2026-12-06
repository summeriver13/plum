"""小资金的成交成本：整手取整 + 每笔最低佣金 + 印花税 + 滑点。

台账里的成本一律记「双边 bp」，那是机构口径：费用与金额成比例，不关心笔数。
小资金反过来——一手 100 股、每笔佣金最低 5 元，单笔金额越小固定收费占比越高：
持仓几十只、换手六成时每月上百笔委托，光最低佣金就能吃掉几个百分点/年；同样策略换成
百万级资金、上千只票，固定收费摊到千分之一以下。所以「能持多少只」与「费用摊不摊得薄」
是同一个问题：机构口径的年化读数在小资金量级不成立。

四条口径：

- **整手**：按目标金额买 100 股整数倍，买不起一手的票直接丢掉（不是留半仓）；
- **只换不调**：老票不动（权重随涨跌漂移），只卖退出的、只买新进的——每月给全仓调平在 5 万
  量级是自杀，这条比 capacity 的「每月调平」更接近实际操作；
- **逐笔收费**：佣金取 ``max(最低佣金, 费率 × 成交额)``，印花税只在卖出收，过户费双边；
- **现金残差**：整手剩下的钱与卖出所得留现金（收益 0），组合仓位因此低于 100%。

持仓金额跨期不按涨跌记账（只记期初金额），与 capacity 同一套简化。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .baselines import annualize
from .rank_model import DEFAULT_QUANTILE, top_quantile_rows

LOT_SIZE = 100
DEFAULT_CAPITALS: tuple[float, ...] = (5e4, 1e5, 3e5, 1e6)
WAN = 1e4


@dataclass(frozen=True)
class CostModel:
    """一笔委托的费用口径；费率按 bp，最低佣金按元。"""

    commission_bp: float = 2.5
    min_commission: float = 5.0
    stamp_bp: float = 5.0  # 印花税，卖出单边
    transfer_bp: float = 0.1  # 过户费，双边
    slippage_bp: float = 0.0  # 滑点，按成交额

    def order_cost(self, notional: float, *, sell: bool) -> float:
        """一笔委托的真实费用（元）：佣金 + 印花税 + 过户费 + 滑点。"""
        if notional <= 0.0:
            return 0.0
        commission = max(self.min_commission, notional * self.commission_bp / 1e4)
        duty = notional * self.stamp_bp / 1e4 if sell else 0.0
        fees = notional * (self.transfer_bp + self.slippage_bp) / 1e4
        return commission + duty + fees


def lot_shares(target_yuan: float, price: float, lot_size: int = LOT_SIZE) -> int:
    """按目标金额买整手（向下取整）；买不起一手返回 0。"""
    if price <= 0.0 or target_yuan <= 0.0:
        return 0
    return int(target_yuan // (price * lot_size)) * lot_size


@dataclass
class LotState:
    """账本状态：现金 + 每只票的持仓金额（买入时冻结）与股数。"""

    cash: float = 0.0
    amounts: dict[str, float] = field(default_factory=dict)
    lots: dict[str, int] = field(default_factory=dict)


def small_capital_curve(
    scored: pd.DataFrame,
    prices: pd.DataFrame,
    capital: float,
    *,
    quantile: float = DEFAULT_QUANTILE,
    count: int | None = None,
    model: CostModel | None = None,
    lot_size: int = LOT_SIZE,
) -> pd.DataFrame:
    """逐期算整手持仓、逐笔费用与净收益；prices 需含 datetime/symbol/close。"""
    if capital <= 0.0:
        raise ValueError(f"资金必须为正：{capital}")
    fee_model = CostModel() if model is None else model
    held = top_quantile_rows(scored, quantile=quantile, count=count).merge(
        prices, on=["datetime", "symbol"], how="left"
    )
    if held["close"].isna().all():
        raise ValueError("收盘价全缺：先确认行情覆盖是否完整")
    state = LotState(cash=capital)
    rows: list[dict[str, object]] = []
    for day, part in held.groupby("datetime", sort=True):
        rows.append({"datetime": pd.Timestamp(str(day)), **_lot_period(part, state, fee_model, lot_size)})
    return pd.DataFrame(rows).set_index("datetime")


def small_capital_table(
    scored: pd.DataFrame,
    prices: pd.DataFrame,
    capitals: Sequence[float] = DEFAULT_CAPITALS,
    *,
    quantile: float = DEFAULT_QUANTILE,
    count: int | None = None,
    model: CostModel | None = None,
    lot_size: int = LOT_SIZE,
) -> pd.DataFrame:
    """资金阶梯表：整手与最低佣金把小资金拖到多少。"""
    rows = {}
    for capital in capitals:
        curve = small_capital_curve(
            scored, prices, capital, quantile=quantile, count=count,
            model=model, lot_size=lot_size,
        )
        rows[f"{capital / WAN:.0f}万"] = {
            "年化毛": annualize(curve["gross"]),
            "年化净": annualize(curve["net"]),
            "平均仓位": float(curve["exposure"].mean()),
            "平均手数": float(curve["lots"].mean()),
            "月均费用bp": float(curve["fees_bp"].mean()),
            "月均笔数": float(curve["orders"].mean()),
            "买不起一手": float(curve["dropped"].mean()),
        }
    return pd.DataFrame(rows).T


def _lot_period(
    part: pd.DataFrame,
    state: LotState,
    model: CostModel,
    lot_size: int,
) -> dict[str, object]:
    """一期：只卖退出的、只买新进的，逐笔扣费后算净收益。"""
    price = part.set_index("symbol")["close"].astype("float64")
    forward = part.set_index("symbol")["forward"].astype("float64")
    selected = [str(name) for name in price.index]
    fees = 0.0
    orders = 0
    proceeds = 0.0
    for symbol in [name for name in state.amounts if name not in set(selected)]:
        amount = state.amounts.pop(symbol)
        state.lots.pop(symbol, None)
        fees += model.order_cost(amount, sell=True)
        proceeds += amount
        orders += 1
    cash = state.cash + proceeds - fees
    fresh = [
        name
        for name in selected
        if name not in state.amounts and np.isfinite(price[name]) and price[name] > 0.0
    ]
    # 每只留一笔佣金的余量，否则最后一只会因为前几只的佣金而买不进
    target = cash / len(fresh) - model.min_commission if fresh else 0.0
    for name in fresh:
        shares = lot_shares(target, float(price[name]), lot_size)
        if shares == 0:
            continue
        amount = shares * float(price[name])
        fee = model.order_cost(amount, sell=False)
        if amount + fee > cash:
            continue
        cash -= amount + fee
        fees += fee
        orders += 1
        state.amounts[name] = amount
        state.lots[name] = shares
    state.cash = cash
    held = pd.Series(state.amounts, dtype="float64")
    equity = float(held.sum() + cash)
    realized = forward.reindex(held.index).fillna(0.0).to_numpy(dtype="float64")
    gross = float(np.sum(held.to_numpy(dtype="float64") * realized) / equity) if equity > 0 else 0.0
    drag = fees / equity if equity > 0 else 0.0
    return {
        "gross": gross,
        "fees": fees,
        "fees_bp": drag * 1e4,
        "net": gross - drag,
        "exposure": float(held.sum() / equity) if equity > 0 else 0.0,
        "lots": float(np.mean(list(state.lots.values()))) / lot_size if state.lots else 0.0,
        "orders": float(orders),
        "dropped": float(len(selected) - int(held.reindex(selected).notna().sum())),
    }
