# honest-backtest

![tests](https://github.com/robertbirch2004-dot/honest-backtest/actions/workflows/tests.yml/badge.svg)

Small, dependency-light (NumPy only) tools for answering one question:
**is this backtest result real, or did I just try enough things that one looked good?**

Try 200 strategies on random noise and the best one will still show a Sharpe ratio
that looks publishable. This library measures how much of a result survives that selection.

```
best-of-200 annualised Sharpe : 1.76     <- looks great
naive PSR (looks significant) : 0.999    <- the usual test is fooled
deflated Sharpe ratio         : 0.494    <- honest answer: coin flip
```
(`examples/noise_demo.py`, seed 42. Every strategy in it is random noise.)

## What is in it

| Function | What it does |
|---|---|
| `probabilistic_sharpe_ratio` | P(true Sharpe > benchmark), adjusted for sample length, skew, kurtosis |
| `expected_max_sharpe` | Sharpe you would expect from the best of N zero-skill strategies |
| `deflated_sharpe_ratio` | PSR measured against that inflated bar, so it accounts for how many things you tried |
| `min_track_record_length` | How many observations you need before a Sharpe is believable |
| `walk_forward` | Expanding or rolling train/test splits with a gap, never training on the future |
| `purged_kfold` | K-fold for overlapping labels: purges leaked training samples, adds an embargo |
| `probability_of_backtest_overfitting` | CSCV estimate of how often the in-sample winner is below median out of sample |

## Usage

```python
import numpy as np
from honest_backtest import deflated_sharpe_ratio, purged_kfold

# returns of the strategy you picked, plus the Sharpe variance across everything you tried
dsr = deflated_sharpe_ratio(best_returns, n_trials=200, trial_sharpe_variance=srs.var(ddof=1))

# label_end[i] = index where sample i's label is resolved (e.g. i + holding period)
for train, test in purged_kfold(len(X), 5, label_end=label_end, embargo=0.01):
    ...
```

Sharpe ratios are per-period. Multiply by `sqrt(periods_per_year)` to annualise.

## Tests

```
python -m unittest discover -s tests -v
```

17 tests. The statistical ones check the code against simulation rather than against itself:
PSR is uniform under the null, `expected_max_sharpe` matches the simulated max of N normals,
the splitters are checked for leakage, and PBO is checked on noise and on a planted real edge.

## Limits (read these)

- `probability_of_backtest_overfitting` is noisy. On pure noise (756 x 200) it averaged 0.54
  over 30 seeds but ranged 0.27 to 0.86. Treat one number as a signal, not a verdict.
- The deflated Sharpe on pure noise also varies run to run. It averages near 0.5 over many
  runs (0.51 for best-of-5, 0.49 for best-of-200, 300 runs each), but a single run can land
  anywhere around that, for example 0.35.
- DSR needs an honest `n_trials`. If you do not count the variants you discarded, it cannot help you.
- Sharpe-based tests assume returns are roughly stationary. They do not fix a bad strategy
  definition, survivorship bias, or unrealistic fill assumptions.

## Method references

- Bailey & Lopez de Prado (2012), *The Sharpe Ratio Efficient Frontier*
- Bailey & Lopez de Prado (2014), *The Deflated Sharpe Ratio*
- Bailey, Borwein, Lopez de Prado & Zhu (2015), *The Probability of Backtest Overfitting*
- Lopez de Prado (2018), *Advances in Financial Machine Learning* (purging and embargo)

This is an independent implementation written from the published formulas.

## AI assistance

This project was written with help from Claude (Anthropic). The test suite, which checks
the math against simulation, is the evidence that it behaves as described.

## License

MIT
