"""Probability of Backtest Overfitting via CSCV.

Bailey, Borwein, Lopez de Prado & Zhu (2015), "The Probability of Backtest
Overfitting". Given the returns of N strategy variants you tried, estimate how
often the in-sample winner ranks at or below the median out of sample.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def _sharpe_cols(m: np.ndarray) -> np.ndarray:
    sd = m.std(axis=0, ddof=1)
    out = np.zeros(m.shape[1])
    ok = sd > 0
    out[ok] = m[:, ok].mean(axis=0) / sd[ok]
    return out


def probability_of_backtest_overfitting(returns, n_blocks: int = 8, max_combinations: int = 2000,
                                        seed: int = 0) -> dict:
    """returns: array (T, N), one column per strategy variant tried.

    Returns dict with `pbo` (0..1), `logits`, and `n_combinations`.
    pbo near 0: the in-sample winner tends to keep winning.
    pbo >= 0.5: selecting the in-sample best is no better than a coin flip.
    """
    m = np.asarray(returns, dtype=float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("returns must be 2-D with at least 2 strategies")
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be an even number >= 2")
    t, n = m.shape
    if t < n_blocks * 2:
        raise ValueError("too few observations for n_blocks")
    block = t // n_blocks
    blocks = [m[i * block:(i + 1) * block] for i in range(n_blocks)]  # remainder dropped
    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    if len(combos) > max_combinations:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(combos), size=max_combinations, replace=False)
        combos = [combos[i] for i in pick]

    logits = []
    for is_ids in combos:
        oos_ids = [i for i in range(n_blocks) if i not in is_ids]
        is_m = np.vstack([blocks[i] for i in is_ids])
        oos_m = np.vstack([blocks[i] for i in oos_ids])
        best = int(np.argmax(_sharpe_cols(is_m)))
        oos_sr = _sharpe_cols(oos_m)
        # relative rank of the IS-best strategy among all strategies OOS (1..N), ties average
        rank = (oos_sr < oos_sr[best]).sum() + 0.5 * ((oos_sr == oos_sr[best]).sum() + 1)
        omega = rank / (n + 1)
        logits.append(math.log(omega / (1.0 - omega)))
    logits_arr = np.array(logits)
    return {"pbo": float((logits_arr <= 0).mean()), "logits": logits_arr, "n_combinations": len(combos)}
