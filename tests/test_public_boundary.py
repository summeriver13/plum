"""公开仓的内容闸门：不许出现私有读数、绝对路径与本地个人信息。

与 tests/test_layering.py 的分工：那边管「谁能 import 谁」，这边管「写进文件里的字」。

禁词清单用相邻字面量拼接：本文件要按名单检查，但名单本身不该出现在检索结果里。
扫的是源码、脚本与入口，不扫测试文件自己。
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import plum

PACKAGE_ROOT = Path(plum.__file__).parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
ENGINE_FILE = PACKAGE_ROOT / "engine" / "backtest" / "engine.py"
RESULT_STORE_FILE = (
    PACKAGE_ROOT / "engine" / "backtest" / "analysis" / "result_store" / "__init__.py"
)
LAKE_FILE = PACKAGE_ROOT / "data" / "lake.py"

#: 私有策略层与私有仓的名字
FORBIDDEN_NAMES = (
    "gr" "aft",
    "ka" "pok",
    "hologram" "_rose",
    "plum" "-alpha",
    "plum" "_alpha",
    "plum" "-records",
    "trials" "-ledger",
    "market" "-data",
)

#: 绝对路径与个人信息（LICENSE 里的版权人行不在此列：本闸只扫代码与脚本）
FORBIDDEN_PATHS = (
    "F" ":/",
    "F" ":\\",
    "C" ":/",
    "C" ":\\",
    "summer" "iver",
    "gitee" ".com",
)

#: 私有实测读数（研究结论原样抄进注释就会命中）
FORBIDDEN_READOUTS = (
    "18." "67",
    "18." "39",
    "23." "24",
    "15." "36",
    "17." "96",
    "960 " "只",
    "换手 " "0.37",
)

#: 私有轮次编号（字母 R 加一两位数字）。放过决定系数（R 平方）这类写法，避免误报。
READOUT_ROUND_PATTERN = re.compile(r"(?<![0-9A-Za-z])R\d{1,2}(?![0-9])(?! ?分)")


def _scan_targets() -> list[Path]:
    files = list(PACKAGE_ROOT.rglob("*.py"))
    files += list((REPO_ROOT / "scripts").rglob("*.py"))
    files.append(REPO_ROOT / "main.py")
    return sorted(path for path in files if path.is_file())


def _imported_targets(tree: ast.Module) -> list[tuple[int, str]]:
    """列出所有 import 目标（含 from X import y 拼出的 X.y）。"""
    targets: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module is None:
                continue
            targets.append((node.lineno, node.module))
            targets.extend(
                (node.lineno, f"{node.module}.{alias.name}") for alias in node.names
            )
    return targets


def test_no_private_package_import() -> None:
    """公开包不认识私有策略包，连 import 名字都不该出现。"""
    for path in _scan_targets():
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for lineno, target in _imported_targets(tree):
            assert target.split(".")[0] != "plum" "_alpha", (
                f"{rel}:{lineno} import 了私有包 {target}"
            )


def test_no_private_name_path_or_readout() -> None:
    """注释与字符串也会泄露，一并扫。"""
    for path in _scan_targets():
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for word in FORBIDDEN_NAMES:
            assert word not in text, f"{rel} 出现私有名字 {word}"
        for fragment in FORBIDDEN_PATHS:
            assert fragment not in text, f"{rel} 出现绝对路径或个人信息 {fragment}"
        for readout in FORBIDDEN_READOUTS:
            assert readout not in text, f"{rel} 出现私有实测读数 {readout}"
        match = READOUT_ROUND_PATTERN.search(text)
        assert match is None, f"{rel} 出现私有轮次编号 {match.group(0) if match else ''}"


def test_result_store_has_no_strategy_family_names() -> None:
    """家族名由策略层自己注册，引擎侧只留默认值。"""
    text = RESULT_STORE_FILE.read_text(encoding="utf-8")
    for word in ("gr" "aft", "ka" "pok", "r" "ose"):
        assert word not in text, f"result_store 又写死了家族名 {word}"


def test_lake_does_not_hardcode_a_sibling_repo() -> None:
    """湖在哪只由环境决定，代码里不出现外部仓的名字。"""
    text = LAKE_FILE.read_text(encoding="utf-8")
    assert "market" "-data" not in text, (
        "lake.py 又硬编码了外部仓名字，改用 QDATA_ROOT / QDATA_ENV_FILE"
    )


def _stub_strategy(module: str) -> type:
    """造一个只带模块路径的假策略类（家族识别只看 __module__）。"""
    stub = type("StubStrategy", (), {})
    stub.__module__ = module
    return stub


def test_strategy_family_defaults_to_plum() -> None:
    from plum.engine.backtest.analysis.result_store import (
        DEFAULT_FAMILY,
        detect_strategy_family,
    )

    assert (
        detect_strategy_family(_stub_strategy("plum.strategy.native.low_valuation"))
        == DEFAULT_FAMILY
    )
    assert DEFAULT_FAMILY == "plum"


def test_family_registry_matches_longest_prefix() -> None:
    """更深的前缀优先，注册顺序不影响结果。"""
    from plum.engine.backtest.analysis.result_store import (
        DEFAULT_FAMILY,
        detect_strategy_family,
        register_strategy_family,
    )

    register_strategy_family("plum.probe.family", "probe")
    assert detect_strategy_family(_stub_strategy("plum.probe.family.x")) == "probe"
    assert detect_strategy_family(_stub_strategy("plum.strategy.x")) == DEFAULT_FAMILY
