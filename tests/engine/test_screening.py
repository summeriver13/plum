"""试验账本筛选闸门：DSR 口径、观测数自由度与样本外门槛。"""

from pathlib import Path

import pytest

from plum.engine.backtest.analysis.screening import (
    DSR_BASIS_PROJECT,
    DSR_BASIS_SINGLE,
    DSR_BASIS_THIN,
    MARKED_SIGNIFICANT,
    Window,
    load_trials,
    period_sharpe,
    screen_ledger,
)

HEADER = (
    "日期,项目,假设,参数,标的数,搜索格数,样本内窗,样本外窗,"
    "成本bp,OOS年化,t值,观测数,结果,结论"
)
IN_SAMPLE = "2018-01-01..2021-12-31"
OUT_SAMPLE = "2022-01-01..2026-10-31"


def build_row(
    t_stat: str = "5.0",
    cost_bp: str = "20",
    in_sample: str = IN_SAMPLE,
    out_sample: str = OUT_SAMPLE,
    grids: str = "12",
    observations: str = "58",
    oos_annual: str = "0.083",
    project: str = "plum",
    declared: str = "待验证",
) -> str:
    return ",".join(
        [
            "2026-11-27",
            project,
            "假设",
            "参数",
            "800",
            grids,
            in_sample,
            out_sample,
            cost_bp,
            oos_annual,
            t_stat,
            observations,
            "结果",
            declared,
        ]
    )


def write_ledger(path: Path, rows: list[str]) -> Path:
    _ = path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def test_load_trials_skips_blank_lines(tmp_path: Path) -> None:
    ledger = write_ledger(tmp_path / "ledger.csv", [build_row(), "", build_row()])
    assert len(load_trials(ledger)) == 2


def test_window_overlap_detection() -> None:
    first = Window.parse(IN_SAMPLE)
    second = Window.parse("2021-01-01..2023-12-31")
    assert first.overlaps(second)


def test_screen_passes_when_all_criteria_hold(tmp_path: Path) -> None:
    ledger = write_ledger(tmp_path / "ledger.csv", [build_row(t_stat="5.0")])
    verdicts = screen_ledger(ledger)
    assert len(verdicts) == 1
    assert verdicts[0].passed
    assert verdicts[0].reasons == ()
    assert 2.0 < verdicts[0].threshold < 4.0


def test_screen_rejects_small_t_stat(tmp_path: Path) -> None:
    ledger = write_ledger(tmp_path / "ledger.csv", [build_row(t_stat="1.0")])
    verdicts = screen_ledger(ledger)
    assert not verdicts[0].passed
    assert "未超过门槛" in verdicts[0].reasons[0]


def test_screen_rejects_zero_cost(tmp_path: Path) -> None:
    ledger = write_ledger(tmp_path / "ledger.csv", [build_row(cost_bp="0")])
    assert not screen_ledger(ledger)[0].passed


def test_screen_rejects_overlapping_windows(tmp_path: Path) -> None:
    ledger = write_ledger(
        tmp_path / "ledger.csv",
        [build_row(in_sample="2018-01-01..2022-06-30", out_sample="2022-01-01..2026-10-31")],
    )
    verdicts = screen_ledger(ledger)
    assert not verdicts[0].passed
    assert "重叠" in verdicts[0].reasons[0]


def test_cumulative_grids_raise_threshold(tmp_path: Path) -> None:
    ledger = write_ledger(
        tmp_path / "ledger.csv", [build_row(grids="12"), build_row(grids="12")]
    )
    first, second = screen_ledger(ledger)
    assert first.cumulative_grids == 12
    assert second.cumulative_grids == 24
    assert second.threshold > first.threshold


def test_grids_accumulate_per_project(tmp_path: Path) -> None:
    ledger = write_ledger(
        tmp_path / "ledger.csv",
        [build_row(grids="12", project="plum"), build_row(grids="30", project="quant")],
    )
    first, second = screen_ledger(ledger)
    assert first.cumulative_grids == 12
    assert second.cumulative_grids == 30


def test_screen_rejects_negative_oos_annual(tmp_path: Path) -> None:
    """每期稳定亏一点的策略方差极小，t 值会很大但符号为负，不能放过。"""
    ledger = write_ledger(tmp_path / "ledger.csv", [build_row(oos_annual="-0.05", t_stat="5.0")])
    verdicts = screen_ledger(ledger)
    assert not verdicts[0].passed
    assert "OOS 年化不为正" in verdicts[0].reasons[0]


def test_screen_rejects_too_few_observations(tmp_path: Path) -> None:
    ledger = write_ledger(tmp_path / "ledger.csv", [build_row(observations="1")])
    verdicts = screen_ledger(ledger)
    assert not verdicts[0].passed
    assert "观测数不足" in verdicts[0].reasons[0]


def test_threshold_rises_when_fewer_observations(tmp_path: Path) -> None:
    """月调 58 个月度观测比日频 1200 个交易日的门槛高。"""
    ledger = write_ledger(
        tmp_path / "ledger.csv",
        [
            build_row(observations="58", project="monthly"),
            build_row(observations="1200", project="daily"),
        ],
    )
    monthly, daily = screen_ledger(ledger)
    assert monthly.cumulative_grids == daily.cumulative_grids
    assert monthly.threshold > daily.threshold


def test_declared_significant_but_failing_is_reported(tmp_path: Path) -> None:
    ledger = write_ledger(
        tmp_path / "ledger.csv", [build_row(t_stat="0.5", declared=MARKED_SIGNIFICANT)]
    )
    trial = load_trials(ledger)[0]
    assert trial.declared == MARKED_SIGNIFICANT
    assert not screen_ledger(ledger)[0].passed


@pytest.mark.parametrize("text", ["2018-01-01", "2018-01-01..", "bad..2020-01-01"])
def test_window_parse_rejects_bad_format(text: str) -> None:
    with pytest.raises(ValueError, match="窗格式"):
        _ = Window.parse(text)


def test_period_sharpe_recovers_per_period_sharpe(tmp_path: Path) -> None:
    """t = 2、观测 100 → 每期 Sharpe = 2 / 10 = 0.2。"""
    ledger = write_ledger(tmp_path / "l.csv", [build_row(t_stat="2.0", observations="100")])
    trial = load_trials(ledger)[0]
    assert period_sharpe(trial) == pytest.approx(0.2)


def test_period_sharpe_is_zero_when_observations_missing(tmp_path: Path) -> None:
    trial = load_trials(write_ledger(tmp_path / "l.csv", [build_row(observations="1")]))[0]
    assert period_sharpe(trial) == 0.0


def test_verdict_carries_dsr_and_its_basis(tmp_path: Path) -> None:
    """账本只有一行时离散度退回单行零假设，裁决必须写明口径。"""
    verdict = screen_ledger(write_ledger(tmp_path / "l.csv", [build_row()]))[0]
    assert 0.0 < verdict.dsr < 1.0
    assert verdict.dsr_basis == DSR_BASIS_SINGLE


def test_dsr_uses_project_spread_once_three_rows_exist(tmp_path: Path) -> None:
    rows = [
        build_row(t_stat="1.0", observations="500"),
        build_row(t_stat="3.0", observations="500"),
        build_row(t_stat="5.0", observations="500"),
    ]
    verdicts = screen_ledger(write_ledger(tmp_path / "l.csv", rows))
    assert {verdict.dsr_basis for verdict in verdicts} == {DSR_BASIS_PROJECT}


def test_dsr_blocks_a_row_that_clears_bonferroni(tmp_path: Path) -> None:
    """t=3.6、观测 1200、累计 50 格：Bonferroni 门槛 3.097 过了，DSR 0.906 没过。"""
    rows = [build_row(t_stat="3.6", observations="1200", grids="50")]
    verdict = screen_ledger(write_ledger(tmp_path / "l.csv", rows))[0]
    assert verdict.trial.t_stat > verdict.threshold
    assert not verdict.passed
    assert verdict.reasons == ("DSR 0.906 低于 0.95（单行假设）",)


def test_dsr_basis_flags_thin_observations(tmp_path: Path) -> None:
    verdict = screen_ledger(write_ledger(tmp_path / "l.csv", [build_row(observations="1")]))[0]
    assert verdict.dsr_basis == DSR_BASIS_THIN
    assert verdict.dsr == 0.0


def test_strong_row_passes_both_gates(tmp_path: Path) -> None:
    """t=5、观测 1200、1 格：两个口径都过。"""
    rows = [build_row(t_stat="5.0", observations="1200")]
    verdict = screen_ledger(write_ledger(tmp_path / "l.csv", rows))[0]
    assert verdict.passed and verdict.dsr > 0.99
