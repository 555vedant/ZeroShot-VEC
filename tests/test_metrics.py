import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from src.evaluation_utils import (
    best_f1_threshold,
    binary_auroc,
    binary_metrics,
    ranking_metrics,
)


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


class RankingMetricsTests(unittest.TestCase):
    def test_supports_emotions_with_different_prompt_counts(self):
        class FakeProcessor:
            def __call__(self, text=None, images=None, **kwargs):
                if text is not None:
                    input_ids = torch.arange(len(text)).reshape(-1, 1)
                    return {
                        "input_ids": input_ids,
                        "attention_mask": torch.ones_like(input_ids),
                    }
                return {"pixel_values": torch.zeros((1, 3, 224, 224))}

        class FakeModel:
            def encode_text(self, input_ids, attention_mask):
                return torch.nn.functional.one_hot(
                    input_ids.squeeze(1) % 512,
                    num_classes=512,
                ).float()

            def encode_images(self, pixel_values):
                return torch.nn.functional.one_hot(
                    torch.tensor([0], device=pixel_values.device),
                    num_classes=512,
                ).float()

        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "painting.png"
            Image.new("RGB", (4, 4)).save(image_path)
            dataset = SimpleNamespace(
                image_to_emotions={str(image_path): {"awe"}}
            )

            with patch(
                "src.datasets.common.get_processor",
                return_value=FakeProcessor(),
            ):
                metrics = ranking_metrics(
                    model=FakeModel(),
                    dataset=dataset,
                    candidate_emotions=["awe", "joy"],
                    device="cpu",
                )

        self.assertEqual(metrics["images"], 1)
        self.assertIn(metrics["hit_at_1"], (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
