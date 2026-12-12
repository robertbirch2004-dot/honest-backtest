"""Time-series cross-validation splitters that avoid look-ahead leakage.

Samples are ordered in time. Each sample i has a label that resolves at index
`label_end[i]` (>= i). If labels are same-bar (no overlap), pass label_end=None.
A training sample leaks if its label window overlaps the test window, so it is
purged. An embargo drops samples right after the test window as well.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np


def walk_forward(n: int, n_splits: int, min_train: int, gap: int = 0,
                 expanding: bool = True) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx). Test blocks are contiguous and later than train.

    `gap` samples are skipped between train and test.
    """
    if n_splits < 1 or min_train < 1 or gap < 0:
        raise ValueError("invalid arguments")
    remaining = n - min_train - gap
    if remaining < n_splits:
        raise ValueError("not enough samples for requested splits")
    size = remaining // n_splits
    for k in range(n_splits):
        test_start = min_train + gap + k * size
        test_end = test_start + size if k < n_splits - 1 else n
        train_end = test_start - gap
        train_start = 0 if expanding else max(0, train_end - min_train)
        yield np.arange(train_start, train_end), np.arange(test_start, test_end)


def purged_kfold(n: int, n_splits: int, label_end=None,
                 embargo: float = 0.0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """K-fold over contiguous blocks with purging and embargo.

    embargo: fraction of n to drop immediately after each test block.
    """
    if n_splits < 2 or n_splits > n:
        raise ValueError("n_splits must be in [2, n]")
    if not 0.0 <= embargo < 1.0:
        raise ValueError("embargo must be in [0, 1)")
    idx = np.arange(n)
    if label_end is None:
        ends = idx.copy()
    else:
        ends = np.asarray(label_end)
        if ends.shape != (n,) or (ends < idx).any():
            raise ValueError("label_end must have length n and label_end[i] >= i")
    emb = int(np.ceil(embargo * n))
    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    for k in range(n_splits):
        a, b = bounds[k], bounds[k + 1]
        test = idx[a:b]
        overlaps = (idx < b) & (ends >= a)           # label window touches test window
        embargoed = (idx >= b) & (idx < b + emb)
        train = idx[~(overlaps | embargoed)]
        yield train, test
