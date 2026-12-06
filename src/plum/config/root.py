"""项目根目录定位。

装成 wheel 之后 ``__file__`` 落在 site-packages 里，靠 ``parents[N]`` 数层数会静默指到
``Lib/`` 之类的目录：``.env``、``data/``、git 状态全都找不到，而且不报错——结果目录里
只剩下一堆看起来正常的数字。所以根目录只按固定顺序解析，不数层数：

1. 环境变量 ``PLUM_ROOT``：部署、CI、以及在别处跑脚本时显式指定；
2. 从本文件向上找到最近的含 ``pyproject.toml`` 的目录：源码树内运行；
3. 当前工作目录：装包后不猜。

这里不做存在性断言：``data/`` 可能还没建，``.env`` 也可能没有，缺了该由使用方报错。
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV_KEY = "PLUM_ROOT"
ROOT_MARKER = "pyproject.toml"


def project_root() -> Path:
    """项目根目录：``PLUM_ROOT`` → 最近的 ``pyproject.toml`` → 当前工作目录。"""
    explicit = os.environ.get(ROOT_ENV_KEY, "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / ROOT_MARKER).is_file():
            return parent
    return Path.cwd()
