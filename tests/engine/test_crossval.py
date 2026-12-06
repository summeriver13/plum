"""Purged k-fold 与 embargo 的切分行为，以及「不 purge 就泄漏」的量化演示。"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from plum.engine.backtest.analysis.crossval import Fold, purged_folds

HORIZON_DAYS = 10
SAMPLE_COUNT = 400


def day_starts(count: int, first: str = "2020-01-01") -> NDArray[np.datetime64]:
    base = np.datetime64(first, "D")
    return base + np.arange(count).astype("timedelta64[D]")


def spans(
    count: int, horizon: int = HORIZON_DAYS
) -> tuple[NDArray[np.datetime64], NDArray[np.datetime64]]:
    starts = day_starts(count)
    return starts, starts + np.timedelta64(horizon, "D")


def naive_blocks(count: int, n_splits: int) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """普通 KFold：只按位置切块，不看标签区间。"""
    folds: list[tuple[NDArray[np.intp], NDArray[np.intp]]] = []
    for block in np.array_split(np.arange(count), n_splits):
        mask = np.zeros(count, dtype=bool)
        mask[block] = True
        folds.append((np.flatnonzero(~mask).astype(np.intp), block.astype(np.intp)))
    return folds


def trending_labels(count: int, horizon: int = HORIZON_DAYS, seed: int = 11) -> NDArray[np.int_]:
    """重叠标签：第 i 个标签是 i+1..i+horizon 这段走势的正负号。

    用带漂移的随机游走，让相邻标签高度一致（实测 98.5% 同号）——真实序列
    在趋势段就是这样，所以泄漏才危险：照抄邻居就能对。
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0012, 0.002, count + horizon)
    curve = np.cumprod(1.0 + steps)
    return np.array(
        [np.sign(curve[i + horizon] - curve[i]) for i in range(count)], dtype=int
    )


def leak_report(
    starts: NDArray[np.datetime64],
    ends: NDArray[np.datetime64],
    labels: NDArray[np.int_],
    train: NDArray[np.intp],
    test: NDArray[np.intp],
) -> tuple[float, float]:
    """返回 (测试集里被重叠训练样本污染的占比, 污染样本上「照抄最近邻居」的命中率)。"""
    exposed = 0
    hits = 0
    for index in test:
        candidates = train[(ends[train] >= starts[index]) & (starts[train] <= ends[index])]
        if candidates.size == 0:
            continue
        exposed += 1
        hits += int(labels[int(candidates.max())] == labels[index])
    share = exposed / len(test)
    return share, (hits / exposed if exposed else float("nan"))


def test_folds_cover_every_sample_exactly_once() -> None:
    starts, ends = spans(200)
    seen = np.sort(np.concatenate([fold.test for fold in purged_folds(starts, ends, 5)]))
    assert np.array_equal(seen, np.arange(200))


def test_train_never_contains_test_indices() -> None:
    starts, ends = spans(120)
    for fold in purged_folds(starts, ends, 4, embargo_pct=0.05):
        assert not np.isin(fold.train, fold.test).any()


def test_no_training_label_overlaps_its_test_span() -> None:
    """随便挑一折：训练样本的标签区间不许压到测试集时间。"""
    starts, ends = spans(300)
    for fold in purged_folds(starts, ends, 5):
        test_start = starts[fold.test].min()
        test_end = ends[fold.test].max()
        overlaps = (ends[fold.train] >= test_start) & (starts[fold.train] <= test_end)
        assert not overlaps.any()


def test_naive_split_leaks_and_purge_removes_it() -> None:
    """验收：同一份重叠标签，普通 KFold 留下可照抄的邻居，purge 后一条不剩。"""
    starts, ends = spans(SAMPLE_COUNT)
    labels = trending_labels(SAMPLE_COUNT)
    naive = naive_blocks(SAMPLE_COUNT, 5)
    purged = [(fold.train, fold.test) for fold in purged_folds(starts, ends, 5)]
    naive_reports = [leak_report(starts, ends, labels, tr, te) for tr, te in naive]
    naive_shares = np.array([share for share, _ in naive_reports])
    naive_hits = np.array([hit for _, hit in naive_reports])
    purged_shares = np.array(
        [leak_report(starts, ends, labels, tr, te)[0] for tr, te in purged]
    )
    assert naive_shares.min() >= 0.12, f"普通 KFold 本该有重叠，实际 {naive_shares}"
    assert np.nanmin(naive_hits) > 0.9, f"照抄邻居本该几乎全对，实际 {naive_hits}"
    assert not purged_shares.any(), f"purge 后不该还剩重叠，实际 {purged_shares}"


def test_embargo_drops_samples_right_after_the_test_block() -> None:
    starts, ends = spans(300, horizon=0)
    fold = purged_folds(starts, ends, 5, embargo_pct=0.05)[1]
    assert fold.embargoed > 0
    test_end = ends[fold.test].max()
    width = np.timedelta64(int(int((starts[-1] - starts[0]).astype(int)) * 0.05), "D")
    inside = (starts[fold.train] > test_end) & (starts[fold.train] <= test_end + width)
    assert not inside.any()


def test_embargo_off_keeps_everything_outside_overlap() -> None:
    starts, ends = spans(300, horizon=0)
    for fold in purged_folds(starts, ends, 5):
        assert fold.embargoed == 0


def test_counts_account_for_every_sample() -> None:
    starts, ends = spans(400)
    for fold in purged_folds(starts, ends, 7, embargo_pct=0.02):
        assert len(fold.train) + len(fold.test) + fold.purged + fold.embargoed == 400


def test_fold_str_reports_counts() -> None:
    fold = Fold(index=0, train=np.arange(3), test=np.arange(3, 5), purged=2, embargoed=1)
    assert str(fold) == "第 0 折：训练 3 条，测试 2 条，purge 2 条，embargo 1 条"


def test_rejects_unsorted_starts() -> None:
    starts, ends = spans(50)
    with pytest.raises(ValueError, match="升序"):
        _ = purged_folds(starts[::-1].copy(), ends[::-1].copy(), 5)


def test_rejects_span_ending_before_it_starts() -> None:
    starts, ends = spans(50)
    ends[10] = starts[10] - np.timedelta64(1, "D")
    with pytest.raises(ValueError, match="结束早于开始"):
        _ = purged_folds(starts, ends, 5)


def test_rejects_mismatched_lengths() -> None:
    starts, ends = spans(50)
    with pytest.raises(ValueError, match="长度不一致"):
        _ = purged_folds(starts, ends[:-1], 5)


def test_rejects_single_or_excess_splits() -> None:
    starts, ends = spans(10)
    with pytest.raises(ValueError, match="折数至少要"):
        _ = purged_folds(starts, ends, 1)
    with pytest.raises(ValueError, match="少于折数"):
        _ = purged_folds(starts, ends, 11)


@pytest.mark.parametrize("embargo", [-0.01, 1.0, 2.0])
def test_rejects_bad_embargo(embargo: float) -> None:
    starts, ends = spans(60)
    with pytest.raises(ValueError, match="embargo"):
        _ = purged_folds(starts, ends, 5, embargo_pct=embargo)
