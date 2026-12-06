"""试验账本闸门 —— 判定一条试错记录能否标 已验证。

判据（与项目文档里试验台账那一节一致）：样本内窗与样本外窗不重叠、
成本 > 0、OOS 年化为正、观测数 >= 2、t 值超过 t_crit(累计搜索格数)、
DSR 不低于 0.95。全过才算过闸。

OOS 年化必须为正：只卡 t 值会放过「每期稳定亏一点」的策略——方差小到极致时
t 值的绝对值会很大，符号却是负的。稳定亏钱不是能力。

为什么用累计搜索格数而不是本行自己的格数：同一个仓里连跑十次、每次
扫 100 组，样本内挑出的最好那组是按 1000 次尝试挑出来的，只按 100 次
校正等于自欺。已知局限：累计按仓聚合，同一仓里互不相关的研究线会被
算进同一族，门槛偏高偏保守。将来要精细划分就得给账本加「族」列。

为什么自由度用观测数而不是样本外窗长度：窗长只说明覆盖多久，不说明 t 值是
几笔收益算出来的。月调策略跑四年只有约 48 个月度观测，按窗长折算会当成上千个
交易日，门槛被低估（df=47 比 df=1200 宽得多）。账本记观测数，闸门直接用。

为什么还要一条 DSR：t 值门槛走的是 Bonferroni（alpha / 累计格数），它只管
「试了多少次」，对收益的偏度峰度一无所知，而且门槛随样本量放大时与试验次数的
关系是硬的 alpha/N。DSR 换成「零 alpha 下 N 次试验的最大 Sharpe 期望」当前置
基准，再按 Sharpe 的渐近标准误算概率，两个口径同时过才算数。DSR 用的每期 Sharpe
由账本反推（t / sqrt(观测数)），试验之间的离散度取自同仓其它行；仓里不足 3 行时
退化成单行的零假设标准误，basis 会写明用的是哪一种——**不许悄悄假设**。
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from plum.engine.backtest.analysis._stats import deflated_sharpe, t_critical

__all__ = [
    "Trial",
    "TrialVerdict",
    "Window",
    "load_trials",
    "screen",
    "screen_ledger",
]

FAMILY_ALPHA = 0.05
MIN_OBSERVATIONS = 2
MIN_PROJECT_ROWS = 3
DSR_MIN = 0.95
DSR_BASIS_PROJECT = "本仓离散"
DSR_BASIS_SINGLE = "单行假设"
DSR_BASIS_THIN = "观测不足"
DECLARED_VERDICTS = ("否证", "待验证", "已验证")
MARKED_SIGNIFICANT = "已验证"
WINDOW_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})$")


@dataclass(frozen=True)
class Window:
    """账本里的样本窗，闭区间。"""

    start: date
    end: date

    def __str__(self) -> str:
        return f"{self.start.isoformat()}..{self.end.isoformat()}"

    @classmethod
    def parse(cls, text: str) -> Window:
        matched = WINDOW_PATTERN.match(text.strip())
        if matched is None:
            raise ValueError(f"窗格式须为 YYYY-MM-DD..YYYY-MM-DD：{text}")
        return cls(
            start=date.fromisoformat(matched.group(1)),
            end=date.fromisoformat(matched.group(2)),
        )

    def overlaps(self, other: Window) -> bool:
        return self.start <= other.end and other.start <= self.end


@dataclass(frozen=True)
class Trial:
    """账本一行。字段名用英文，与 CSV 的中文列名在 load_trials 里对应。"""

    record_date: date
    project: str
    hypothesis: str
    params: str
    symbols: int
    grid_size: int
    in_sample: Window
    out_of_sample: Window
    cost_bp: float
    oos_annual: float
    t_stat: float
    observations: int
    result: str
    declared: str


@dataclass(frozen=True)
class TrialVerdict:
    """闸门裁决。reasons 为空表示三条判据全过。"""

    trial: Trial
    cumulative_grids: int
    threshold: float
    dsr: float
    dsr_basis: str
    passed: bool
    reasons: tuple[str, ...]


def _parse_row(row: dict[str, str]) -> Trial:
    return Trial(
        record_date=date.fromisoformat(row["日期"].strip()),
        project=row["项目"].strip(),
        hypothesis=row["假设"].strip(),
        params=row["参数"].strip(),
        symbols=int(row["标的数"]),
        grid_size=int(row["搜索格数"]),
        in_sample=Window.parse(row["样本内窗"]),
        out_of_sample=Window.parse(row["样本外窗"]),
        cost_bp=float(row["成本bp"]),
        oos_annual=float(row["OOS年化"]),
        t_stat=float(row["t值"]),
        observations=int(row["观测数"]),
        result=row["结果"].strip(),
        declared=row["结论"].strip(),
    )


def load_trials(path: str | Path) -> list[Trial]:
    """按文件顺序读账本，跳过空行。列名对不上就抛 KeyError。"""
    ledger = Path(path)
    with ledger.open(encoding="utf-8", newline="") as handle:
        return [
            _parse_row(row)
            for row in csv.DictReader(handle)
            if any((value or "").strip() for value in row.values())
        ]




def period_sharpe(trial: Trial) -> float:
    """账本一行隐含的每期 Sharpe：t 值 / sqrt(观测数)。

    t 值本来就是「均值 / 标准误」，与每期 Sharpe 只差 sqrt(n) 这个因子，
    所以账本不用另存 Sharpe。观测数不足 2 时返回 0，那种行本来就会被
    「观测数不足」判掉。
    """
    if trial.observations < MIN_OBSERVATIONS:
        return 0.0
    return trial.t_stat / math.sqrt(trial.observations)


def _null_sr_std(n_obs: int) -> float:
    """正态收益下单次试验 Sharpe 的零假设标准误（Lo 2002）。"""
    return math.sqrt(1.0 / max(1.0, float(n_obs) - 1.0))


def project_sr_std(trials: list[Trial]) -> dict[str, float]:
    """按仓算各次试验每期 Sharpe 的样本离散度，行数不够的仓不入表。

    这是 DSR 里 E[max SR] 的分母。仓里只有一两行时样本方差没有意义，
    交给调用方退回单行零假设，并把 basis 写清楚。
    """
    grouped: dict[str, list[float]] = {}
    for trial in trials:
        grouped.setdefault(trial.project, []).append(period_sharpe(trial))
    spreads: dict[str, float] = {}
    for project, values in grouped.items():
        if len(values) < MIN_PROJECT_ROWS:
            continue
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        if variance > 0.0:
            spreads[project] = math.sqrt(variance)
    return spreads


def _deflate(trial: Trial, cumulative_grids: int, sr_std: float | None) -> tuple[float, str]:
    """算 (DSR, 用的哪种离散度)。观测数不足 2 时 DSR 记 0。"""
    if trial.observations < MIN_OBSERVATIONS:
        return 0.0, DSR_BASIS_THIN
    observed = period_sharpe(trial)
    if sr_std is not None and sr_std > 0.0:
        std, basis = sr_std, DSR_BASIS_PROJECT
    else:
        std, basis = _null_sr_std(trial.observations), DSR_BASIS_SINGLE
    return deflated_sharpe(observed, trial.observations, std, cumulative_grids), basis


def screen(
    trial: Trial,
    cumulative_grids: int,
    alpha: float = FAMILY_ALPHA,
    sr_std: float | None = None,
) -> TrialVerdict:
    """按累计搜索格数算门槛，逐条列出不过的原因。

    sr_std 是同仓各次试验每期 Sharpe 的离散度；给 None 就按单行零假设算，
    裁决里的 dsr_basis 会写明用的是哪一种。
    """
    degrees_of_freedom = max(1.0, float(trial.observations) - 1.0)
    threshold = t_critical(alpha / max(1, cumulative_grids), degrees_of_freedom)
    reasons: list[str] = []
    if trial.in_sample.overlaps(trial.out_of_sample):
        reasons.append("样本内窗与样本外窗重叠")
    if trial.cost_bp <= 0.0:
        reasons.append(f"成本bp 不大于 0：{trial.cost_bp:g}")
    if not math.isfinite(trial.oos_annual) or trial.oos_annual <= 0.0:
        reasons.append(f"OOS 年化不为正：{trial.oos_annual:g}")
    if trial.observations < MIN_OBSERVATIONS:
        reasons.append(f"观测数不足 {MIN_OBSERVATIONS}：{trial.observations}")
    if not math.isfinite(trial.t_stat) or trial.t_stat <= threshold:
        reasons.append(f"t 值 {trial.t_stat:.3f} 未超过门槛 {threshold:.3f}")
    dsr, dsr_basis = _deflate(trial, cumulative_grids, sr_std)
    if not math.isfinite(dsr) or dsr < DSR_MIN:
        reasons.append(f"DSR {dsr:.3f} 低于 {DSR_MIN:.2f}（{dsr_basis}）")
    return TrialVerdict(
        trial=trial,
        cumulative_grids=cumulative_grids,
        threshold=threshold,
        dsr=dsr,
        dsr_basis=dsr_basis,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def screen_ledger(path: str | Path, alpha: float = FAMILY_ALPHA) -> list[TrialVerdict]:
    """整本账过闸。累计搜索格数按仓累加，顺序即账本行序。"""
    trials = load_trials(path)
    spreads = project_sr_std(trials)
    verdicts: list[TrialVerdict] = []
    cumulative: dict[str, int] = {}
    for trial in trials:
        cumulative[trial.project] = cumulative.get(trial.project, 0) + trial.grid_size
        verdicts.append(
            screen(
                trial,
                cumulative[trial.project],
                alpha=alpha,
                sr_std=spreads.get(trial.project),
            )
        )
    return verdicts
