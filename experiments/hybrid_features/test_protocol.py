"""Small checks for participant isolation and the no-freezing metric convention."""
import unittest

import numpy as np
import pandas as pd

from run import evaluate, make_folds


class ProtocolTests(unittest.TestCase):
    def test_no_freezing_does_not_become_balanced_accuracy(self):
        result = evaluate(np.array([0, 0]), np.array([.1, .9]), .5)
        self.assertTrue(np.isnan(result["balanced_accuracy"]))
        self.assertTrue(np.isnan(result["sensitivity"]))
        self.assertTrue(np.isnan(result["roc_auc"]))
        self.assertEqual(result["specificity"], .5)

    def test_balanced_accuracy_and_threshold_boundary(self):
        result = evaluate(np.array([0, 0, 1, 1]), np.array([.1, .5, .9, .8]), .5)
        self.assertEqual(result["balanced_accuracy"], .75)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["tp"], 2)

    def test_original_rotation_and_participant_isolation(self):
        meta = pd.DataFrame([(f"S{i:02d}", y) for i in range(1, 11)
                             for y in ([0] if i in [4, 10] else [0, 1])],
                            columns=["subject", "y"])
        folds = make_folds(meta)
        self.assertEqual(len(folds), 10)
        self.assertEqual(folds[0]["validation"], ["S02", "S03"])
        self.assertEqual(folds[2]["validation"], ["S05", "S06"])
        self.assertEqual(folds[-1]["validation"], ["S01", "S02"])
        for fold in folds:
            tr, va, te = set(fold["training"]), set(fold["validation"]), {fold["test"]}
            self.assertFalse(tr & va or tr & te or va & te)
            self.assertEqual(tr | va | te, set(meta.subject))
            self.assertFalse(va & {"S04", "S10"})


if __name__ == "__main__":
    unittest.main()
