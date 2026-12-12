import unittest

import numpy as np

from honest_backtest import (
    deflated_sharpe_ratio, expected_max_sharpe, min_track_record_length,
    probabilistic_sharpe_ratio, probability_of_backtest_overfitting,
    purged_kfold, sharpe_ratio, walk_forward,
)


class StatsTests(unittest.TestCase):
    def test_psr_is_calibrated_under_null(self):
        # Zero-skill normal returns: PSR(0) should be ~uniform, mean ~0.5.
        rng = np.random.default_rng(1)
        vals = [probabilistic_sharpe_ratio(rng.normal(0, 0.01, 250)) for _ in range(1500)]
        self.assertAlmostEqual(float(np.mean(vals)), 0.5, delta=0.03)
        frac_above_95 = float(np.mean(np.array(vals) > 0.95))
        self.assertAlmostEqual(frac_above_95, 0.05, delta=0.02)

    def test_psr_rises_with_sample_length(self):
        rng = np.random.default_rng(2)
        r = rng.normal(0.001, 0.01, 2000)
        self.assertGreater(probabilistic_sharpe_ratio(r), probabilistic_sharpe_ratio(r[:100]))

    def test_expected_max_matches_simulation(self):
        rng = np.random.default_rng(3)
        for n in (10, 100, 1000):
            sim = rng.standard_normal((4000, n)).max(axis=1).mean()
            self.assertAlmostEqual(expected_max_sharpe(n, 1.0), sim, delta=0.12)

    def test_expected_max_edge_cases(self):
        self.assertEqual(expected_max_sharpe(1, 5.0), 0.0)
        self.assertLess(expected_max_sharpe(10, 1.0), expected_max_sharpe(100, 1.0))
        with self.assertRaises(ValueError):
            expected_max_sharpe(0, 1.0)

    def test_dsr_penalises_many_trials(self):
        rng = np.random.default_rng(4)
        r = rng.normal(0.0008, 0.01, 500)
        v = 0.0004
        self.assertGreater(deflated_sharpe_ratio(r, 1, v), deflated_sharpe_ratio(r, 500, v))

    def test_selection_bias_is_exposed(self):
        # Best of 200 pure-noise strategies looks great; DSR must reject it.
        rng = np.random.default_rng(5)
        trials = rng.normal(0, 0.01, (500, 200))
        srs = np.array([sharpe_ratio(trials[:, i]) for i in range(200)])
        best = trials[:, int(srs.argmax())]
        self.assertGreater(probabilistic_sharpe_ratio(best), 0.95)  # naive test is fooled
        self.assertLess(deflated_sharpe_ratio(best, 200, float(srs.var(ddof=1))), 0.95)

    def test_min_track_record(self):
        rng = np.random.default_rng(6)
        r = rng.normal(0.001, 0.01, 1000)
        n_needed = min_track_record_length(r)
        self.assertTrue(np.isfinite(n_needed))
        self.assertEqual(min_track_record_length(-np.abs(r)), float("inf"))

    def test_sharpe_validation(self):
        with self.assertRaises(ValueError):
            sharpe_ratio([0.1])
        self.assertEqual(sharpe_ratio([0.01, 0.01, 0.01]), 0.0)


class SplitTests(unittest.TestCase):
    def test_walk_forward_never_trains_on_future(self):
        for train, test in walk_forward(100, 4, min_train=40, gap=3):
            self.assertLess(train.max() + 3, test.min() + 1)
            self.assertGreaterEqual(test.min() - train.max(), 4)

    def test_walk_forward_covers_tail_exactly(self):
        tests = np.concatenate([t for _, t in walk_forward(100, 4, min_train=40)])
        self.assertTrue((tests == np.arange(40, 100)).all())

    def test_walk_forward_rolling_window_size(self):
        for train, _ in walk_forward(100, 3, min_train=30, expanding=False):
            self.assertEqual(len(train), 30)

    def test_purged_kfold_no_label_overlap(self):
        n, horizon = 200, 10
        ends = np.minimum(np.arange(n) + horizon, n - 1)
        for train, test in purged_kfold(n, 5, label_end=ends, embargo=0.02):
            self.assertEqual(set(train) & set(test), set())
            for j in train:
                self.assertFalse(j <= test.max() and ends[j] >= test.min())
            after = train[train > test.max()]
            if len(after):
                self.assertGreaterEqual(after.min() - test.max() - 1, 4)  # embargo = ceil(.02*200)

    def test_purged_kfold_without_overlap_is_plain_kfold(self):
        folds = list(purged_kfold(100, 4))
        self.assertEqual([len(tr) for tr, _ in folds], [75, 75, 75, 75])
        self.assertEqual(sorted(np.concatenate([te for _, te in folds])), list(range(100)))

    def test_purged_kfold_validation(self):
        with self.assertRaises(ValueError):
            list(purged_kfold(10, 1))
        with self.assertRaises(ValueError):
            list(purged_kfold(10, 3, label_end=np.zeros(10, dtype=int) - 1))


class PBOTests(unittest.TestCase):
    def test_pure_noise_is_near_half(self):
        rng = np.random.default_rng(7)
        res = probability_of_backtest_overfitting(rng.normal(0, 0.01, (800, 40)))
        self.assertGreater(res["pbo"], 0.35)
        self.assertLess(res["pbo"], 0.65)

    def test_real_edge_gives_low_pbo(self):
        rng = np.random.default_rng(8)
        m = rng.normal(0, 0.01, (800, 40))
        m[:, 0] += 0.004  # one strategy with a genuine, persistent edge
        res = probability_of_backtest_overfitting(m)
        self.assertLess(res["pbo"], 0.1)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            probability_of_backtest_overfitting(np.zeros((100, 1)))
        with self.assertRaises(ValueError):
            probability_of_backtest_overfitting(np.zeros((100, 5)), n_blocks=3)


if __name__ == "__main__":
    unittest.main()
