"""market_path 的解析口径。

它是唯一锚到仓根的路径：写入侧（build_plum_market_from_qdata.py --out-dir）
本来就按仓根写，读取侧若按 CWD 读，两仓启动就会读到不同的副本。
"""

from pathlib import Path

import pytest

from plum.config import get_config, reset_config
from plum.config.root import project_root


@pytest.fixture(autouse=True)
def _fresh_config(monkeypatch: pytest.MonkeyPatch):
    """每个用例都从干净的配置单例出发，结束后不把环境变量留给后续用例。"""
    monkeypatch.delenv("PLUM_ROOT", raising=False)
    monkeypatch.delenv("PLUM_DATA_MARKET_PATH", raising=False)
    reset_config()
    yield
    reset_config()


def test_market_path_anchors_to_repo_root():
    market_path = get_config().data.market_path

    assert market_path.is_absolute()
    assert market_path == project_root() / "data" / "market"


def test_absolute_market_path_is_kept_as_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    custom = tmp_path / "copy" / "1d"

    monkeypatch.setenv("PLUM_DATA_MARKET_PATH", str(custom))
    reset_config()

    assert get_config().data.market_path == custom


def test_output_paths_stay_relative_to_cwd():
    """输出路径跟着启动目录走，研究产物不该被写进公开仓。"""
    data = get_config().data

    assert not data.results_path.is_absolute()
    assert not data.factors_path.is_absolute()


def test_plum_root_moves_the_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PLUM_ROOT", str(tmp_path))
    reset_config()

    assert get_config().data.market_path == tmp_path / "data" / "market"
