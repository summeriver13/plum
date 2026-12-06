"""分层约束：下层不认识上层。

依赖方向（自下而上）：

    rule → data → factors → engine → strategy

各层的白名单写死在这里，越过就是分层破损——多一条依赖，公开包就多绑一个子包，
单独复用某一层（比如只拿 rule 算涨跌停）会连带拖入整条链。

TYPE_CHECKING 里的导入不算运行时依赖，跳过。
"""

from __future__ import annotations

import ast
from pathlib import Path

import plum

PACKAGE_ROOT = Path(plum.__file__).parent

#: 各层允许依赖的兄弟层（不含自身）
ALLOWED: dict[str, set[str]] = {
    "rule": set(),
    "config": set(),
    "data": {"config"},
    "factors": {"config", "data"},
    "engine": {"config", "data", "rule"},
    "signals": {"config", "data", "rule", "engine"},
}

TOP_LEVEL = set(ALLOWED)


def _module_imports(tree: ast.Module) -> set[str]:
    """收集模块级运行时 import 的 plum 子包（跳过 TYPE_CHECKING 块内）。"""
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            continue
        for child in ast.walk(node):
            names: list[str] = []
            if isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
                names.append(child.module)
            elif isinstance(child, ast.Import):
                names.extend(alias.name for alias in child.names)
            for name in names:
                parts = name.split(".")
                if len(parts) > 1 and parts[0] == "plum" and parts[1] in TOP_LEVEL:
                    found.add(parts[1])
    return found


def _is_type_checking(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "TYPE_CHECKING"
    if isinstance(node, ast.Attribute):
        return node.attr == "TYPE_CHECKING"
    return False


def test_layers_only_import_downward() -> None:
    """只往下依赖：越过白名单就是分层破损。"""
    violations: list[str] = []
    for layer, allowed in ALLOWED.items():
        for path in (PACKAGE_ROOT / layer).rglob("*.py"):
            rel = path.relative_to(PACKAGE_ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for target in sorted(_module_imports(tree)):
                if target == layer:
                    continue
                if target not in allowed:
                    violations.append(f"{rel} 依赖 {target}")
    assert not violations, "分层破损：\n" + "\n".join(violations)


def test_engine_is_free_of_factor_implementations() -> None:
    """因子实现由策略侧注入，引擎只认 Protocol。"""
    engine = PACKAGE_ROOT / "engine"
    for path in engine.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "from plum.factors" not in text, (
            f"{path.relative_to(PACKAGE_ROOT).as_posix()} 又 import 了因子实现"
        )
