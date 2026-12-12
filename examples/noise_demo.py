"""Pick the best of 200 strategies that are pure noise, then test it honestly."""
import numpy as np
from honest_backtest import (sharpe_ratio, probabilistic_sharpe_ratio,
                             deflated_sharpe_ratio, probability_of_backtest_overfitting)

rng = np.random.default_rng(42)
T, N = 756, 200                      # ~3 years of daily returns, 200 variants tried
trials = rng.normal(0, 0.01, (T, N)) # zero true skill by construction
srs = np.array([sharpe_ratio(trials[:, i]) for i in range(N)])
best = trials[:, srs.argmax()]

print(f"best-of-{N} annualised Sharpe : {sharpe_ratio(best, 252):.2f}")
print(f"naive PSR (looks significant) : {probabilistic_sharpe_ratio(best):.3f}")
print(f"deflated Sharpe ratio         : {deflated_sharpe_ratio(best, N, srs.var(ddof=1)):.3f}")
print(f"probability of overfitting    : {probability_of_backtest_overfitting(trials)['pbo']:.2f}")
