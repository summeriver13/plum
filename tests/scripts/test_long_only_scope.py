"""只做多（ADR-0019）：空头腿与多空读数是理论诊断，标签必须写明不可交易。"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
ANALYSIS = ROOT / "src" / "plum" / "engine" / "backtest" / "analysis"
MARK = "理论，不可空"
KEY = re.compile(r'"([^"\n]*(?:空头腿|多空)[^"\n]*)"\s*:')  # 曲线/对照表的标签键


def test_short_leg_labels_are_marked_untradable() -> None:
    """A 股券源跟不上月换 37% 的九百只票，多空价差不可实现。"""
    offenders = [
        f"{path.name}: {match.group(1)}"
        for path in sorted([*SCRIPTS.glob("explore_*.py"), *ANALYSIS.glob("*.py")])
        for match in KEY.finditer(path.read_text(encoding="utf-8"))
        if MARK not in match.group(1)
    ]

    assert offenders == [], f"空头腿与多空价差是理论诊断，标签要带「{MARK}」（ADR-0019）：{offenders}"
