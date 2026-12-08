"""Check repeat estimates against explicit prefix enumeration and analytic gradients."""

import unittest

import numpy as np

from fashion_rank.repeat import adjust, count_repeats, fit_beta, fit_prior


class TestRepeat(unittest.TestCase):
    def test_prefix_oracle(self):
        rng = np.random.default_rng(2026)
        rows = [rng.integers(1, 7, size=i).tolist() for i in range(22)]
        rows.extend([[3] * 9, [0, 6, 1, 2, 6, 0], []])
        expected_hits = np.zeros(7, dtype=int)
        expected_n = np.zeros(7, dtype=int)
        for user, row in enumerate(rows):
            if user in (0, 12):
                continue
            seq = [i for i in row if i]
            for cut in range(1, len(seq) - 2):
                for item in set(seq[:cut]):
                    expected_n[item] += 1
                    expected_hits[item] += int(item in seq[cut:cut + 3])
        h, n = count_repeats(iter(rows), 6, excluded=(0, 12))
        np.testing.assert_array_equal(h, expected_hits)
        np.testing.assert_array_equal(n, expected_n)

    def test_prior_and_seen_only(self):
        prior = fit_prior([0, 2, 0, 0], [0, 3, 7, 0])
        pooled = 3 / 12
        rate = (2 + 150 * pooled) / 153
        self.assertAlmostEqual(prior[1], np.log(rate / (1 - rate)) - np.log(1 / 3))
        self.assertEqual(prior[3], 0)
        raw = np.array([1.0, 0.5, -np.inf])
        result = adjust([0, 1], [1, 2, 0], raw, prior, [0.2, 0.3])
        np.testing.assert_allclose(result, [1.2 + 0.3 * prior[1], 0.5, -np.inf])
        self.assertEqual(raw[0], 1.0)

    def test_newton_solution(self):
        ids = np.array([[1, 2, 0], [1, 2, 3], [2, 0, 0]])
        truth = [[1, 1, 0], [3, 2, 2], [1, 0, 0]]
        base = np.array([[0.1, 1.0, -np.inf], [1.0, -0.2, 0.6], [2, -np.inf, -np.inf]])
        seen = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 0]], dtype=bool)
        prior = np.array([0, 0.6, -0.2, 0.1])
        beta = fit_beta(ids, truth, base, seen, prior)
        grad = 0.03 * beta
        for j, target in enumerate(([1, 0, 0], [0, 0.5, 0.5])):
            x = np.column_stack([seen[j], seen[j] * prior[ids[j]]])
            p = np.exp(base[j] + x @ beta)
            grad += x.T @ (p / p.sum() - target) / 2
        np.testing.assert_allclose(grad, 0, atol=1e-8)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            count_repeats([[3]], 2)
        with self.assertRaises(ValueError):
            count_repeats([[1]], 1, excluded=[1])
        with self.assertRaises(ValueError):
            fit_prior([0, 2], [0, 1])
        with self.assertRaises(ValueError):
            fit_beta([[1]], [[2]], [[0]], [[True]], [0, 0])


if __name__ == "__main__":
    unittest.main()
