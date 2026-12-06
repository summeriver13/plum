"""图表公共样式 — 配色、字体、布局工具。"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")  # 非交互后端，消除 tkinter 线程警告
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

# ── 配色方案 ──────────────────────────────────────────

PALETTE = {
    "equity": "#1f77b4",  # 策略净值 - 蓝
    "benchmark": "#7f7f7f",  # 基准 - 灰
    "drawdown": "#d62728",  # 回撤 - 红
    "profit": "#2ca02c",  # 盈利 - 绿
    "loss": "#d62728",  # 亏损 - 红
    "sharpe": "#ff7f0e",  # 夏普 - 橙
    "heatmap_cmap": "RdYlGn",  # 热力图配色
    "scatter_profit": "#2ca02c",
    "scatter_loss": "#d62728",
}

# ── 全局样式 ──────────────────────────────────────────

FIG_DPI = 120
FONT_FAMILY = "SimHei"


def set_style() -> None:
    """全局 matplotlib 样式 — 配置中文字体。"""
    matplotlib.rcParams.update(
        {
            "figure.dpi": FIG_DPI,
            "font.family": "sans-serif",
            "font.sans-serif": [FONT_FAMILY, "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,  # 中文环境下负号正常显示
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def new_figure(
    nrows: int = 1, ncols: int = 1, figsize: tuple[float, float] = (12, 6)
) -> tuple[Any, Any]:
    """创建新图，返回 (fig, axes)。"""
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    return fig, axes


def percent_formatter(ax: Any) -> None:
    """Y 轴百分比格式化。"""
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))


def money_formatter(ax: Any) -> None:
    """Y 轴金额格式化（万元）。"""

    def _fmt(value: float, _: object) -> str:
        if abs(value) >= 1e4:
            return f"{value / 1e4:.0f}万"
        return f"{value:.0f}"

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt))


def save_and_close(fig: Any, path: str) -> None:
    """保存图片并关闭。"""
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
