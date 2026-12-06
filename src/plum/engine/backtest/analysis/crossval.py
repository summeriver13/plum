"""Purged k-fold 与 embargo —— 标签重叠时的交叉验证切分。

普通 KFold 在金融标签上是泄漏的：一笔标签描述的是「持有到 t1 的收益」，
训练集里紧挨测试集的那几条样本，其标签区间会伸进测试时间里，模型等于
提前看了答案（AFML 第 7 章）。这里按时间切块，切完把标签区间与测试集
重叠的训练样本剔掉（purge），再在测试集之后留一段按时间比例算的缓冲
（embargo），挡住标签没重叠但特征高度自相关的那部分。

不依赖 sklearn：切分只返回下标，训练与打分由调用方自己接。返回的
Fold 还记了剔掉多少条，便于判断 purge 是不是把训练集削空了。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

IndexArray = np.ndarray[Any, np.dtype[np.intp]]
TimeArray = np.ndarray[Any, np.dtype[np.datetime64]]

MIN_SPLITS = 2
DEFAULT_SPLITS = 5
NS_PER_DAY = 86_400 * 10**9


@dataclass(frozen=True)
class Fold:
    """一折的下标与剔除统计。train/test 互不相交，test 是连续时间块。"""

    index: int
    train: IndexArray
    test: IndexArray
    purged: int
    embargoed: int

    def __str__(self) -> str:
        return (
            f"第 {self.index} 折：训练 {len(self.train)} 条，测试 {len(self.test)} 条，"
            f"purge {self.purged} 条，embargo {self.embargoed} 条"
        )


def purged_folds(
    starts: TimeArray,
    ends: TimeArray,
    n_splits: int = DEFAULT_SPLITS,
    embargo_pct: float = 0.0,
) -> list[Fold]:
    """按标签区间切 n_splits 折，剔掉与测试集重叠和落在 embargo 里的训练样本。

    starts[i] / ends[i] 是第 i 条样本的标签起始与结束时间（三重障碍就是事件
    触发到障碍命中，固定持有期就是入场到出场）。样本必须按 starts 升序，因为
    折是连续时间块；乱序直接报错，免得静默按错误顺序切。

    embargo_pct 是整个样本跨度的时间比例（AFML 的 h，常用 0.01），只作用于
    测试块之后的样本——之前的样本由 purge 负责。
    """
    start_ns = np.asarray(starts, dtype="datetime64[ns]").astype("int64")
    end_ns = np.asarray(ends, dtype="datetime64[ns]").astype("int64")
    _check_inputs(start_ns, end_ns, n_splits, embargo_pct)
    embargo_width = int((start_ns[-1] - start_ns[0]) * embargo_pct)
    folds: list[Fold] = []
    for index, test in enumerate(np.array_split(np.arange(start_ns.size), n_splits)):
        test_start = int(start_ns[test].min())
        test_end = int(end_ns[test].max())
        candidate = np.ones(start_ns.size, dtype=bool)
        candidate[test] = False
        overlap = (end_ns >= test_start) & (start_ns <= test_end)
        after = (start_ns > test_end) & (start_ns <= test_end + embargo_width)
        purged = candidate & overlap
        embargoed = candidate & after & ~overlap
        train = np.flatnonzero(candidate & ~overlap & ~after).astype(np.intp)
        folds.append(
            Fold(
                index=index,
                train=train,
                test=test.astype(np.intp),
                purged=int(purged.sum()),
                embargoed=int(embargoed.sum()),
            )
        )
    return folds


def _check_inputs(
    start_ns: np.ndarray[Any, np.dtype[np.int64]],
    end_ns: np.ndarray[Any, np.dtype[np.int64]],
    n_splits: int,
    embargo_pct: float,
) -> None:
    if start_ns.size != end_ns.size:
        raise ValueError(f"起止时间长度不一致：{start_ns.size} vs {end_ns.size}")
    if n_splits < MIN_SPLITS:
        raise ValueError(f"折数至少要 {MIN_SPLITS}：{n_splits}")
    if start_ns.size < n_splits:
        raise ValueError(f"样本数 {start_ns.size} 少于折数 {n_splits}")
    if not 0.0 <= embargo_pct < 1.0:
        raise ValueError(f"embargo 须在 [0, 1) 内：{embargo_pct}")
    if bool((end_ns < start_ns).any()):
        raise ValueError("有样本的标签结束早于开始，先修标签再切折")
    if bool((np.diff(start_ns) < 0).any()):
        raise ValueError("样本须按标签开始时间升序排好再切折")
