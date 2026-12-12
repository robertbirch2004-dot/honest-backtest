"""Sharpe-ratio statistics that account for non-normality and multiple testing.

References:
  Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier".
  Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio".

All Sharpe ratios here are per-period (not annualised) unless a function says
otherwise. Annualise by multiplying by sqrt(periods_per_year).
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


def sharpe_ratio(returns, periods_per_year: int | None = None) -> float:
    """Sample Sharpe ratio (risk-free = 0). Per-period unless annualised."""
    r = np.asarray(returns, dtype=float)
    if r.size < 2:
        raise ValueError("need at least 2 returns")
    sd = r.std(ddof=1)
    if sd == 0:
        return 0.0
    sr = r.mean() / sd
    if periods_per_year:
        sr *= math.sqrt(periods_per_year)
    return float(sr)


def _moments(returns):
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=0)
    if sd == 0:
        return 0.0, 3.0
    z = (r - r.mean()) / sd
    skew = float((z ** 3).mean())
    kurt = float((z ** 4).mean())  # non-excess: normal -> 3
    return skew, kurt


def probabilistic_sharpe_ratio(returns, benchmark_sr: float = 0.0) -> float:
    """P(true Sharpe > benchmark_sr), given sample length, skew and kurtosis.

    `benchmark_sr` is per-period, same units as `sharpe_ratio(returns)`.
    """
    r = np.asarray(returns, dtype=float)
    t = r.size
    if t < 3:
        raise ValueError("need at least 3 returns")
    sr = sharpe_ratio(r)
    skew, kurt = _moments(r)
    denom_sq = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom_sq <= 0:
        return float("nan")
    z = (sr - benchmark_sr) * math.sqrt(t - 1) / math.sqrt(denom_sq)
    return _N.cdf(z)


def expected_max_sharpe(n_trials: int, trial_sharpe_variance: float) -> float:
    """Expected maximum Sharpe among `n_trials` strategies with zero true skill.

    `trial_sharpe_variance` is the variance of the per-period Sharpe ratios
    across the trials you actually tried.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if trial_sharpe_variance < 0:
        raise ValueError("variance must be >= 0")
    if n_trials == 1:
        return 0.0
    g = EULER_GAMMA
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(trial_sharpe_variance) * ((1.0 - g) * a + g * b)


def deflated_sharpe_ratio(returns, n_trials: int, trial_sharpe_variance: float) -> float:
    """Probability the selected strategy's Sharpe is real after `n_trials` tries.

    Values near 1 are strong evidence; values below ~0.95 mean the result is
    plausibly the best of many lucky draws.
    """
    benchmark = expected_max_sharpe(n_trials, trial_sharpe_variance)
    return probabilistic_sharpe_ratio(returns, benchmark_sr=benchmark)


def min_track_record_length(returns, benchmark_sr: float = 0.0, confidence: float = 0.95) -> float:
    """Number of observations needed for the Sharpe to beat `benchmark_sr`
    at the given confidence. Returns inf if the sample Sharpe is not above it."""
    r = np.asarray(returns, dtype=float)
    sr = sharpe_ratio(r)
    if sr <= benchmark_sr:
        return float("inf")
    skew, kurt = _moments(r)
    z = _N.inv_cdf(confidence)
    var_term = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    return 1.0 + var_term * (z / (sr - benchmark_sr)) ** 2
