"""因果诊断原语：配对裁决、置换安慰剂、噪声特征安慰剂、冻结模型单点干预。

为什么单独一层：`rank_model` 只回答「这组分数赚多少」，`importance` 只回答「折外打分掉多少」，
两个都判不了「换一个决定会不会赚更多」。要判这件事需要三件互相独立的东西：

- **配对差**：两个候选在同一轮、同一批标的上各自做决定，逐期相减再算 t。不能拿两条曲线的年化
  相减——年化把路径压成一个数，配对信息全丢，标准误也没了。
- **置换安慰剂**：保持每期收益分布与权重不变，只在同日截面内打乱「哪只票拿哪个收益」重算组合
  收益。得到的是「如果持仓与收益没关系」的分布。实际值能不能落在这条分布之外，是持仓与收益
  是否对齐的必要条件；显著不等于策略有效，只说明对齐确实存在（或存在前视）。
- **冻结模型干预**：`do(z_j = 0)` 只改一列输入、不重拟合。这与 `--drop` 的消融是两件事：
  丢掉一列再拟合会让共线特征的系数重新分配，量出来的是「换一个模型」；冻结权重只改一列量出来的
  是「同一段思考里少看一个因素」。Pearl 第三层要的是后者。

四条口径（都有对应测试，别改）：

1. **标准化之后置零**：输入的特征列必须已经截面标准化，干预就是把该列写成 0.0，绝不再做一次
   z-score——再标准化会把干预洗掉（零方差列会直接变 NaN）。
2. **零费用加性守恒**：钱包差必须等于「权重差 × 次期收益」逐期求和。成立的前提是不扣成本、
   两边用同一份收益、权重每期和为 1；误差超过 `CONSERVATION_TOLERANCE` 直接抛错，不许悄悄
   放过——守恒破了说明权重或收益对不齐，读数不可解释。
3. **同日打乱**：置换与 MDA 基线都只在同一天内打乱，保住当天的截面分布，只打断「谁拿哪个值」。
4. **等权持仓**：选出 `ceil(截面数 × quantile)` 只（或前 count 只），权重 1/n；与
   `rank_model.portfolio_returns` 的等权口径一致，但不是缓冲带/平滑那套有状态的口径。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ._stats import t_critical, t_stat_of_mean, t_upper_cdf
from .importance import _shuffle_within_date
from .model_selection import DEFAULT_COST_BP, prepare_samples, sample_arrays
from .rank_model import (
    DEFAULT_QUANTILE,
    TRIM_FRACTION,
    RidgeFit,
    fit_ridge,
    net_returns,
    ridge_predict,
    top_quantile_rows,
)
from .screening import FAMILY_ALPHA

CONSERVATION_TOLERANCE = 1e-12
DEFAULT_SEED = 42
DEFAULT_PERMUTATIONS = 200
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
KEY_COLUMNS = ("datetime", "symbol")


@dataclass(frozen=True)
class PairedDifference:
    """两个逐期收益序列的配对差 `d_t = b - a`。

    `p_better` 就是 `P(b > a)`：均匀先验下 b 的均值大于 a 的概率，与
    `_stats.probabilistic_sharpe` 的 `Φ(z)` 同源，只是换成 t 分布（自由度 = 期数 - 1）。
    它回答的是「谁更好」，不是「差异是否有经济意义」——n 很大时 1bp 也能显著，n 很小时 50bp 也
    不显著。`periods` 是共同期数，也是自由度的来源。
    """

    mean: float
    median: float
    trimmed: float
    t_stat: float
    p_better: float
    periods: int


@dataclass(frozen=True)
class PermutationPlacebo:
    """同日打乱持仓与收益对应关系后的零分布。

    `actual` 是真实持仓的逐期收益均值，`null` 是 n_perm 次打乱的同一统计量；`p_value` 是单边
    （实际 > 随机）尾概率，加一修正是为了不让 200 次打乱给出 0。
    """

    actual: float
    null_mean: float
    null_std: float
    p_value: float
    null: np.ndarray
    periods: int


@dataclass(frozen=True)
class NoisePlacebo:
    """注入纯噪声特征后的逐 seed 配对结果。

    `threshold` 是账本闸门的 Bonferroni 门槛 `t_crit(alpha / seed 数, 轮数 - 1)`，与
    `screening.screen` 同一套代数。`promoted` 为真表示至少一个 seed 越过了门槛——纯噪声越闸，
    说明门槛或实现有洞。
    """

    rows: pd.DataFrame
    diffs: dict[int, pd.Series]
    threshold: float
    periods: int
    promoted: bool


@dataclass(frozen=True)
class Intervention:
    """一次单点干预的结果：持仓变化、钱包变化与守恒误差。"""

    feature: str
    overlap: pd.DataFrame
    paired: PairedDifference
    wallets: pd.DataFrame
    conservation: float


@dataclass(frozen=True)
class CounterfactualDo:
    """`do(z_j = 0)` 的完整读数：主干预、安慰剂列、同日打乱基线与冻结权重。"""

    main: Intervention
    placebo: Intervention
    frozen_weights: pd.Series
    shuffle_mean: float
    shuffle_std: float
    shuffle_repeats: int


def decision_overlap(weights_a: pd.DataFrame, weights_b: pd.DataFrame) -> pd.DataFrame:
    """逐期比较两边的持仓集合：Jaccard、重合率（小组合被覆盖的比例）与翻转率。

    只看「持有什么」，不看权重多少：权重漂移导致的换手是另一件事（`weights.run_weights` 的
    turnover）。日期取并集，某天只有一边有持仓时对面按空集算——那天的 flip 就是 1，这正是
    「候选根本没选出东西」该有的读数。
    """
    left = _holdings(weights_a)
    right = _holdings(weights_b)
    rows: list[dict[str, Any]] = []
    for day in sorted(set(left) | set(right)):
        here, there = left.get(day, set()), right.get(day, set())
        common = len(here & there)
        union = len(here | there)
        rows.append(
            {
                "datetime": day,
                "jaccard": common / union if union else 1.0,
                "overlap": common / min(len(here), len(there))
                if here and there
                else 0.0,
                "flip": 1.0 - common / union if union else 0.0,
                "n_a": len(here),
                "n_b": len(there),
                "n_common": common,
            }
        )
    return pd.DataFrame(rows).set_index("datetime")


def paired_difference(returns_a: pd.Series, returns_b: pd.Series) -> PairedDifference:
    """逐期差 `b - a` 的均值、中位、5% 截尾均值、按轮 t 与单边 P(b 更好)。

    共同期数少于 2 直接报错：一个观测算不出标准误。差全相等时 t 退化——全 0 记 0（P=0.5），
    常数非零记无穷（P 取 0 或 1），别让方差为 0 把整个诊断打断。
    """
    first = pd.Series(returns_a, dtype="float64")
    second = pd.Series(returns_b, dtype="float64")
    common = first.index.intersection(second.index)
    if len(common) < 2:
        raise ValueError(f"共同期数不足 2：{len(common)}")
    a = first.reindex(common).to_numpy(dtype="float64")
    b = second.reindex(common).to_numpy(dtype="float64")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("收益序列含非有限值：先清干净再配对")
    diff = np.sort(b - a)
    statistic = _t_of(diff)
    return PairedDifference(
        mean=float(diff.mean()),
        median=float(np.median(diff)),
        trimmed=_trimmed_mean(diff),
        t_stat=statistic,
        p_better=_p_better(statistic, len(diff) - 1),
        periods=int(len(diff)),
    )


def permutation_placebo(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    n_perm: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> PermutationPlacebo:
    """同日截面内打乱标的与次期收益的对应关系，看实际持仓收益落在零分布哪里。

    `returns` 要含该期**全部可选标的**的收益，不只是持仓的那些：打乱池就是当天的截面。
    权重不重新归一，和小于 1 就当留现金——归一化会把「只买得起一半」的仓位也放大成满仓。
    任何一期对不上（日期缺、代码格式不一致、对齐后权重和变了）直接抛错：静默丢名字会让
    「基准错位」伪装成一个温和的 p 值，而它正是这个函数要抓的东西。

    统计量是**相对当日截面均值**的超额：不减去当日均值，零分布会整体跟着市场漂移走，p 值
    就变成在检验「这段时间大盘涨没涨」，而不是「持仓与收益对不对齐」。
    """
    if n_perm < 1:
        raise ValueError(f"置换次数至少 1：{n_perm}")
    held = _require(weights, ("datetime", "symbol", "weight")).dropna(subset=["weight"])
    pool = _require(returns, ("datetime", "symbol", "forward")).dropna(
        subset=["forward"]
    )
    held = held.reset_index(drop=True)
    pool = pool.reset_index(drop=True)
    stamps = pd.to_datetime(pool["datetime"]).to_numpy(dtype="datetime64[ns]")
    names = pool["symbol"].astype(str).to_numpy(dtype=object)
    values = pool["forward"].to_numpy(dtype="float64")
    order = np.argsort(stamps, kind="stable")
    stamps, names, values = stamps[order], names[order], values[order]
    starts = np.flatnonzero(np.r_[True, stamps[1:] != stamps[:-1]])
    ends = np.r_[starts[1:], stamps.size]
    for start, end in zip(starts, ends, strict=True):
        values[start:end] -= float(values[start:end].mean())
    lookup: dict[pd.Timestamp, dict[str, int]] = {}
    blocks: dict[pd.Timestamp, tuple[int, int]] = {}
    for start, end in zip(starts, ends):
        day = pd.Timestamp(stamps[start])
        lookup[day] = {
            str(name): int(start + offset)
            for offset, name in enumerate(names[start:end])
        }
        blocks[day] = (int(start), int(end))
    staged: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]] = {}
    wanted: dict[pd.Timestamp, float] = {}
    for day, part in held.groupby("datetime", sort=True):
        stamp = pd.Timestamp(str(day))
        wanted[stamp] = float(part["weight"].sum())
        table = lookup.get(stamp)
        if table is None:
            continue
        codes = part["symbol"].astype(str)
        keep = codes.isin(table).to_numpy()
        if not keep.any():
            continue
        rows = np.array([table[code] for code in codes[keep]], dtype="int64")
        staged[stamp] = (rows, part["weight"].to_numpy(dtype="float64")[keep])
    if not wanted:
        raise ValueError("权重表是空的")
    if set(wanted) != set(staged):
        raise ValueError(f"{len(set(wanted) - set(staged))} 期持仓所在日期不在收益池里")
    for stamp, (_, share) in staged.items():
        if abs(wanted[stamp] - float(share.sum())) > 1e-9:
            raise ValueError(
                f"{stamp.date()} 持仓代码对不上收益池：对齐后权重和 {float(share.sum()):.6f}，"
                f"原权重和 {wanted[stamp]:.6f}"
            )

    def score(vector: np.ndarray) -> float:
        return float(
            np.mean(
                [float(np.dot(share, vector[rows])) for rows, share in staged.values()]
            )
        )

    actual = score(values)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype="float64")
    for step in range(n_perm):
        permuted = values.copy()
        for start, end in blocks.values():
            permuted[start:end] = rng.permutation(values[start:end])
        null[step] = score(permuted)
    hits = int((null >= actual).sum())
    return PermutationPlacebo(
        actual=actual,
        null_mean=float(null.mean()),
        null_std=float(null.std(ddof=1)) if n_perm > 1 else 0.0,
        p_value=(hits + 1.0) / (n_perm + 1.0),
        null=null,
        periods=len(staged),
    )


def equal_weight_picks(
    frame: pd.DataFrame,
    scores: Any,
    *,
    quantile: float = DEFAULT_QUANTILE,
    count: int | None = None,
) -> pd.DataFrame:
    """按分数取一边分位（或前 count 只）等权，返回 (datetime, symbol, weight)。"""
    columns = _require(frame, (*KEY_COLUMNS, "forward"))
    scored = pd.DataFrame(
        {
            "datetime": columns["datetime"].to_numpy(),
            "symbol": columns["symbol"].to_numpy(),
            "prediction": np.asarray(scores, dtype="float64"),
            "forward": columns["forward"].to_numpy(dtype="float64"),
        }
    ).reset_index(drop=True)
    rows = top_quantile_rows(scored, "prediction", quantile, count=count)
    size = rows.groupby("datetime")["symbol"].transform("size")
    return rows.assign(weight=1.0 / size)[["datetime", "symbol", "weight"]]


def intervened_scores(fit: RidgeFit, z: Any, column: str) -> np.ndarray:
    """冻结权重下把 `column` 置 0 后的分数：`Σ_{k≠j} w_k z_k + b`。

    不做再标准化、不重拟合、不改入参。数学上等于 `base - w_j × z_j`——保留这个显式写法是
    为了让「置零」这件事在代码里看得见，而不是靠一个减法的巧合。
    """
    if column not in fit.features:
        raise ValueError(f"特征不在模型里：{column}（{list(fit.features)}）")
    matrix = np.array(z, dtype="float64", copy=True)
    matrix[:, fit.features.index(column)] = 0.0
    return ridge_predict(fit, matrix)


def counterfactual_do(
    frame: pd.DataFrame,
    fit: RidgeFit,
    column: str,
    *,
    quantile: float = DEFAULT_QUANTILE,
    count: int | None = None,
    placebo: str | None = None,
    shuffle_repeats: int = 0,
    seed: int = DEFAULT_SEED,
) -> CounterfactualDo:
    """冻结模型、把一列标准化后的特征置 0，重算持仓与零费用钱包差。

    三件对照都必须给：安慰剂列（默认取 |w| 最小的一列，排除被判的那列）证明「改一列」本身
    不产生收益；同日打乱基线给出「这一列本来就没信息」时的钱包差量级；守恒误差证明权重与
    收益确实对齐了。

    钱包是**零费用毛口径**：扣了成本，加性守恒就不再成立，而且成本差本身要单独按换手算。
    """
    if shuffle_repeats < 0:
        raise ValueError(f"打乱次数不能为负：{shuffle_repeats}")
    if column not in fit.features:
        raise ValueError(f"特征不在模型里：{column}（{list(fit.features)}）")
    usable = _require(frame, (*KEY_COLUMNS, "forward", *fit.features))
    matrix = usable[list(fit.features)].to_numpy(dtype="float64")
    if not np.isfinite(matrix).all():
        raise ValueError("特征含非有限值：先清洗面板")
    orig = equal_weight_picks(
        usable, ridge_predict(fit, matrix), quantile=quantile, count=count
    )
    main = _intervention(
        usable, orig, intervened_scores(fit, matrix, column), column, quantile, count
    )
    control = placebo or _smallest_weight(fit, exclude=column)
    aside = _intervention(
        usable, orig, intervened_scores(fit, matrix, control), control, quantile, count
    )
    shuffle_mean, shuffle_std = _shuffle_baseline(
        usable,
        fit,
        column,
        orig,
        quantile=quantile,
        count=count,
        repeats=shuffle_repeats,
        seed=seed,
    )
    return CounterfactualDo(
        main=main,
        placebo=aside,
        frozen_weights=pd.Series(fit.weights, index=list(fit.features), name="weight"),
        shuffle_mean=shuffle_mean,
        shuffle_std=shuffle_std,
        shuffle_repeats=int(shuffle_repeats),
    )


def noise_feature_placebo(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str],
    *,
    alpha: float,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    quantile: float = DEFAULT_QUANTILE,
    count: int | None = None,
    cost_bp: float = DEFAULT_COST_BP,
    name: str = "noise_placebo",
) -> NoisePlacebo:
    """给特征集加一列独立标准正态噪声，同口径重拟合，看配对差能否越过账本门槛。

    这是「多塞一列没用也会不会误晋升」的自检：真噪声既不该被晋升，也不该显著变差。门槛用
    `t_crit(alpha / seed 数, 轮数 - 1)`，与 `screening.screen` 的 Bonferroni 同一套代数；
    单边（t 为正才叫「噪声反而更好」）。样本内拟合、样本外配对，参数由调用方给。
    """
    if name in features:
        raise ValueError(f"噪声列名与特征重名：{name}")
    if not seeds:
        raise ValueError("至少要给一个 seed")
    names = list(features)
    usable = prepare_samples(train, names)
    x, y, weight = sample_arrays(usable, names)
    base_fit = fit_ridge(x, y, sample_weight=weight, alpha=alpha, features=tuple(names))
    base_pred = ridge_predict(base_fit, test[names].to_numpy(dtype="float64"))
    base_net = _net(test, base_pred, quantile=quantile, count=count, cost_bp=cost_bp)
    threshold = t_critical(FAMILY_ALPHA / len(seeds), max(1, len(base_net) - 1))
    rows: list[dict[str, Any]] = []
    diffs: dict[int, pd.Series] = {}
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        noisy = np.column_stack([x, rng.standard_normal(x.shape[0])])
        probe = fit_ridge(
            noisy, y, sample_weight=weight, alpha=alpha, features=tuple([*names, name])
        )
        shifted = np.column_stack(
            [test[names].to_numpy(dtype="float64"), rng.standard_normal(len(test))]
        )
        probe_net = _net(
            test,
            ridge_predict(probe, shifted),
            quantile=quantile,
            count=count,
            cost_bp=cost_bp,
        )
        paired = paired_difference(base_net, probe_net)
        common = base_net.index.intersection(probe_net.index)
        diffs[int(seed)] = (
            probe_net.reindex(common) - base_net.reindex(common)
        ).rename(f"seed_{seed}")
        rows.append(
            {
                "seed": int(seed),
                "均值": paired.mean,
                "中位": paired.median,
                "t值": paired.t_stat,
                "P(更好)": paired.p_better,
                "误晋升": bool(paired.t_stat > threshold),
            }
        )
    table = pd.DataFrame(rows).set_index("seed")
    return NoisePlacebo(
        rows=table,
        diffs=diffs,
        threshold=float(threshold),
        periods=int(len(base_net)),
        promoted=bool(table["误晋升"].any()),
    )


def _intervention(
    frame: pd.DataFrame,
    orig: pd.DataFrame,
    scores: np.ndarray,
    feature: str,
    quantile: float,
    count: int | None,
) -> Intervention:
    """一次干预的持仓对比 + 钱包差 + 守恒误差；守恒破了直接抛错。"""
    do = equal_weight_picks(frame, scores, quantile=quantile, count=count)
    returns = frame[["datetime", "symbol", "forward"]].dropna().reset_index(drop=True)
    both = orig.rename(columns={"weight": "w_orig"}).merge(
        do.rename(columns={"weight": "w_do"}),
        on=list(KEY_COLUMNS),
        how="outer",
        sort=True,
    )
    both = both.merge(returns, on=list(KEY_COLUMNS), how="left", sort=True)
    if bool(both["forward"].isna().any()):
        raise ValueError("有期持仓找不到次期收益：权重与收益没对齐")
    share = both["w_orig"].fillna(0.0).to_numpy(dtype="float64")
    moved = both["w_do"].fillna(0.0).to_numpy(dtype="float64")
    earned = both["forward"].to_numpy(dtype="float64")
    pieces = pd.DataFrame(
        {
            "datetime": both["datetime"],
            "orig": share * earned,
            "do": moved * earned,
            "change": (moved - share) * earned,
        }
    )
    wallets = pieces.groupby("datetime", sort=True)[["orig", "do", "change"]].sum()
    wallets["diff"] = wallets["do"] - wallets["orig"]
    error = float((wallets["diff"] - wallets["change"]).abs().max())
    if not math.isfinite(error) or error > CONSERVATION_TOLERANCE:
        raise ValueError(f"加性守恒破了：{error:g} > {CONSERVATION_TOLERANCE:g}")
    return Intervention(
        feature=feature,
        overlap=decision_overlap(orig, do),
        paired=paired_difference(wallets["orig"], wallets["do"]),
        wallets=wallets,
        conservation=error,
    )


def _shuffle_baseline(
    frame: pd.DataFrame,
    fit: RidgeFit,
    column: str,
    orig: pd.DataFrame,
    *,
    quantile: float,
    count: int | None,
    repeats: int,
    seed: int,
) -> tuple[float, float]:
    """同日打乱该列后的钱包差均值：MDA 口径的「这列本来就没信息」量级。"""
    if repeats <= 0:
        return 0.0, 0.0
    matrix = frame[list(fit.features)].to_numpy(dtype="float64")
    dates = frame["datetime"].to_numpy()
    index = fit.features.index(column)
    returns = frame[["datetime", "symbol", "forward"]].dropna().reset_index(drop=True)
    reference = _wallet(orig, returns)
    rng = np.random.default_rng(seed)
    means: list[float] = []
    for _ in range(repeats):
        scrambled = matrix.copy()
        scrambled[:, index] = _shuffle_within_date(matrix[:, index], dates, rng)
        picks = equal_weight_picks(
            frame, ridge_predict(fit, scrambled), quantile=quantile, count=count
        )
        means.append(float((_wallet(picks, returns) - reference).mean()))
    spread = float(np.std(means, ddof=1)) if len(means) > 1 else 0.0
    return float(np.mean(means)), spread


def _wallet(picks: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    merged = picks.merge(returns, on=list(KEY_COLUMNS), how="inner")
    if merged.empty:
        raise ValueError("持仓与收益没有交集")
    return (
        pd.DataFrame(
            {
                "datetime": merged["datetime"],
                "value": merged["weight"] * merged["forward"],
            }
        )
        .groupby("datetime", sort=True)["value"]
        .sum()
    )


def _net(
    frame: pd.DataFrame,
    scores: np.ndarray,
    *,
    quantile: float,
    count: int | None,
    cost_bp: float,
) -> pd.Series:
    scored = pd.DataFrame(
        {
            "datetime": frame["datetime"].to_numpy(),
            "symbol": frame["symbol"].to_numpy(),
            "prediction": np.asarray(scores, dtype="float64"),
            "forward": frame["forward"].to_numpy(dtype="float64"),
        }
    )
    return net_returns(scored, quantile=quantile, cost_bp=cost_bp, count=count)


def _smallest_weight(fit: RidgeFit, *, exclude: str) -> str:
    names = [name for name in fit.features if name != exclude]
    if not names:
        raise ValueError("模型只有一列特征，没有安慰剂列可选")
    magnitude = np.abs(np.asarray(fit.weights, dtype="float64"))
    lookup = {name: magnitude[pos] for pos, name in enumerate(fit.features)}
    return min(names, key=lambda name: lookup[name])


def _holdings(weights: pd.DataFrame) -> dict[pd.Timestamp, set[str]]:
    frame = _require(weights, KEY_COLUMNS)
    grouped: dict[pd.Timestamp, set[str]] = {}
    for day, part in frame.groupby("datetime", sort=True):
        grouped[pd.Timestamp(str(day))] = set(part["symbol"].astype(str))
    return grouped


def _require(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"缺少列：{missing}")
    return frame


def _t_of(sorted_diff: np.ndarray) -> float:
    if sorted_diff.size < 2:
        raise ValueError(f"算 t 值至少要 2 个观测：{sorted_diff.size}")
    if float(np.ptp(sorted_diff)) > 0.0:
        return t_stat_of_mean(sorted_diff.tolist())
    center = float(sorted_diff[0])
    if center == 0.0:
        return 0.0
    return math.copysign(math.inf, center)


def _p_better(statistic: float, degrees_of_freedom: float) -> float:
    """`P(均值 > 0)`：t 分布对称，右尾换成 `-t` 才不会把符号读反。

    直接用 `t_upper_cdf(t)` 是「零假设下看到这么大差异的概率」，那是 p 值不是后验概率；
    t 为正时它反而小于 0.5，把「更好」读成「更差」。
    """
    if not math.isfinite(statistic):
        return 1.0 if statistic > 0.0 else 0.0
    return t_upper_cdf(-statistic, degrees_of_freedom)


def _trimmed_mean(sorted_values: np.ndarray) -> float:
    """双侧各去掉 5% 的均值，与 `rank_model` 的截尾口径共用 TRIM_FRACTION。"""
    cut = int(sorted_values.size * TRIM_FRACTION)
    kept = sorted_values[cut : sorted_values.size - cut] if cut else sorted_values
    return float(kept.mean()) if kept.size else float(sorted_values.mean())
