import unittest

import numpy as np

from fashion_rank.demo import run
from fashion_rank.ranking import ablate, evaluate, fuse
from fashion_rank.visual import mixed_items, routed_scores


class RankingTest(unittest.TestCase):
    def test_one_based_ranks_and_overlap(self):
        scores = dict(fuse(range(1, 21), [100, 15]))
        self.assertAlmostEqual(scores[15], 1 / 23 + 0.45 / 10)
        self.assertGreater(scores[15], scores[5])
        self.assertEqual(fuse([2, 1], [1, 2], visual_weight=1)[0][0], 1)

    def test_invalid_lists(self):
        for items in ([0], [-1], [2, 2], [2.5]):
            with self.assertRaises(ValueError):
                fuse(items, [])
        with self.assertRaises(ValueError):
            ablate([], range(1, 21), np.zeros(20), [], np.zeros(21), [0, 0], exclude=[5])

    def test_gate_and_mask(self):
        p = routed_scores([1], [[0], [1], [2], [3]], [0]*4, {2: 1, 4: 1},
                          0.6, supported=[True, True, False, True])
        np.testing.assert_allclose(p, [0.4, 0.3, 0, 0.3])
        self.assertEqual(routed_scores([1], [[1]], [0], {}, 0.9)[0], 1)
        self.assertEqual(routed_scores([1], [[1]], [0], {1: 2}, 0.1)[0], 1)
        with self.assertRaises(ValueError):
            routed_scores([1], [[1]], [0], {0: 2}, 0.1)

    def test_projection_orientation_and_missing(self):
        result = mixed_items([[1, 1], [1, 2]], [[1, 2], [0, 0]], [[1, 0], [3, 2]])
        np.testing.assert_allclose(result, [[2, 8], [1, 2]])

    def test_metrics(self):
        metrics = evaluate([1, 2, 3], [2, 2])
        self.assertAlmostEqual(metrics["ndcg20"], 1 / np.log2(3))
        self.assertEqual(metrics["recall20"], 1)
        self.assertIsNone(metrics["tail_recall20"])
        self.assertEqual(evaluate([1, 2], [1, 4], tail=[4])["tail_recall20"], 0)

    def test_demo_contract(self):
        self.assertEqual(run(), run())
        for result in run()["runs"].values():
            self.assertEqual(len(set(result["top20"])), 20)
            self.assertNotIn(2, result["top20"])
            self.assertEqual(len(result["entered"]), len(result["left"]))

    def test_order_only(self):
        rows = ablate([4], range(1, 26), np.zeros(25), [8, 7, 4],
                      np.zeros(26), [0.1, 0], exclude=[7])
        self.assertEqual(rows["base"][0], 1)
        self.assertEqual(rows["repeat"][0], 4)
        self.assertNotIn(7, rows["both"])
        self.assertEqual(set(rows["visual"]), set(rows["base"]))


if __name__ == "__main__":
    unittest.main()
