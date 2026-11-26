import unittest

import torch

from src.evaluation_utils import best_f1_threshold, binary_auroc, binary_metrics


class BinaryMetricsTests(unittest.TestCase):
    def test_threshold_selection_maximizes_f1(self):
        scores = torch.tensor([0.4, 0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        labels = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])

        threshold, selected_f1 = best_f1_threshold(scores, labels)

        self.assertAlmostEqual(threshold, 0.4)
        self.assertAlmostEqual(selected_f1, 0.5)
        self.assertEqual(binary_metrics(scores, labels, threshold)["f1"], selected_f1)

    def test_auroc_gives_half_credit_for_tied_positive_and_negative(self):
        scores = torch.tensor([0.5, 0.5])
        labels = torch.tensor([0, 1])

        self.assertEqual(binary_auroc(scores, labels), 0.5)

    def test_auroc_orders_unequal_scores(self):
        scores = torch.tensor([0.9, 0.8, 0.2, 0.1])
        labels = torch.tensor([1, 0, 1, 0])

        self.assertEqual(binary_auroc(scores, labels), 0.75)


if __name__ == "__main__":
    unittest.main()
