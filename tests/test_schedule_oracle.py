"""The scheduling-signal oracle's scoring (scripts/schedule_oracle.py)."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.schedule_oracle import auc, capture, frame_errors


class OracleScoringTests(unittest.TestCase):
    def test_auc_perfect_random_and_ties(self) -> None:
        labels = np.array([True, True, False, False])
        self.assertEqual(auc(np.array([3.0, 4.0, 1.0, 2.0]), labels), 1.0)
        self.assertEqual(auc(np.array([1.0, 2.0, 3.0, 4.0]), labels), 0.0)
        self.assertEqual(auc(np.array([1.0, 1.0, 1.0, 1.0]), labels), 0.5)  # all tied: no information
        self.assertTrue(np.isnan(auc(np.array([1.0, 2.0]), np.array([True, True]))))
        # Missing signals ranked lowest (-inf) count as "never fires".
        self.assertEqual(auc(np.array([5.0, -np.inf, -np.inf, -np.inf]), labels), 0.75)

    def test_capture_counts_only_positive_gain_in_the_top_fraction(self) -> None:
        scores = np.array([4.0, 3.0, 2.0, 1.0])
        gain = np.array([2.0, -1.0, 2.0, 0.0])
        self.assertEqual(capture(scores, gain, 0.25), 0.5)  # top frame holds 2 of 4 positive
        self.assertEqual(capture(scores, gain, 0.75), 1.0)
        self.assertTrue(np.isnan(capture(scores, np.zeros(4), 0.5)))

    def test_frame_errors_count_misses_false_positives_and_switches(self) -> None:
        box = np.array([10.0, 10.0, 20.0, 20.0])
        far = np.array([200.0, 200.0, 20.0, 20.0])
        gt = {1: [(1, box)], 2: [(1, box)], 3: [(1, box)]}
        pred = {1: [(7, box)], 2: [(8, box), (9, far)]}  # frame 2: ID switch + FP; frame 3: miss
        self.assertEqual(frame_errors(gt, pred), {1: (0, 0, 0), 2: (0, 1, 1), 3: (1, 0, 0)})


if __name__ == "__main__":
    unittest.main()
