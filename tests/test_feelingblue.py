import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.evaluate_multiple_runs import METRICS, _aggregate, _parse_seeds
from src.datasets.feelingblue.dataset import (
    FeelingBlueDataset,
    relative_ranking_loss,
    relative_ranking_metrics,
)
from utils.config import _configured_training_seeds


class FeelingBluePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.image_dir = self.root / "wikiart"
        self.image_dir.mkdir()
        self.score_file = self.root / "feelingblue_relative_scores.csv"

        with self.score_file.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["emotion", "image_id", "filename", "score"],
            )
            writer.writeheader()
            for index, (anger_score, sadness_score) in enumerate(
                ((0.1, 0.8), (0.5, 0.5), (0.9, 0.2)),
            ):
                filename = f"image_{index}.png"
                Image.new("RGB", (4, 4), color=(index * 50, 0, 0)).save(
                    self.image_dir / filename
                )
                writer.writerow(
                    {
                        "emotion": "anger",
                        "image_id": f"image_{index}",
                        "filename": filename,
                        "score": anger_score,
                    }
                )
                writer.writerow(
                    {
                        "emotion": "sadness",
                        "image_id": f"image_{index}",
                        "filename": filename,
                        "score": sadness_score,
                    }
                )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _dataset(self, split):
        return FeelingBlueDataset(
            split=split,
            val_ratio=0.34,
            split_seed=21,
            score_file=self.score_file,
            image_dir=self.image_dir,
        )

    def test_splits_images_without_leakage_and_preserves_scores(self):
        train = self._dataset("train")
        validation = self._dataset("val")
        all_data = self._dataset("all")

        self.assertFalse(set(train.image_to_emotions) & set(validation.image_to_emotions))
        self.assertEqual(len(all_data), 6)
        self.assertEqual(train.split_signature, validation.split_signature)
        sample = all_data[0]
        self.assertGreaterEqual(sample["score"], -1.0)
        self.assertLessEqual(sample["score"], 1.0)
        self.assertEqual(sample["image"].mode, "RGB")

    def test_ranking_loss_prefers_correct_score_order(self):
        emotions = ["anger", "anger"]
        scores = [0.1, 0.9]

        correctly_ordered = relative_ranking_loss(
            torch.tensor([0.0, 2.0], requires_grad=True),
            emotions,
            scores,
        )
        incorrectly_ordered = relative_ranking_loss(
            torch.tensor([2.0, 0.0], requires_grad=True),
            emotions,
            scores,
        )

        self.assertLess(correctly_ordered.item(), incorrectly_ordered.item())
        correctly_ordered.backward()

    def test_ranking_metrics_return_perfect_order_scores(self):
        metrics = relative_ranking_metrics(
            [
                ("anger", 0.1, 0.2),
                ("anger", 0.5, 0.4),
                ("anger", 0.9, 0.8),
                ("sadness", 0.1, 0.3),
                ("sadness", 0.5, 0.5),
                ("sadness", 0.9, 0.7),
            ]
        )

        self.assertAlmostEqual(metrics["macro_spearman"], 1.0)
        self.assertAlmostEqual(metrics["macro_pairwise_accuracy"], 1.0)
        self.assertEqual(metrics["per_emotion"]["anger"]["compared_pairs"], 3)

    def test_multiple_run_aggregation_reports_mean_and_standard_deviation(self):
        runs = [
            {
                "validation": {
                    "relative_ranking": {
                        "macro_spearman": 0.4,
                        "macro_pairwise_accuracy": 0.6,
                        "pairwise_accuracy": 0.7,
                    }
                }
            },
            {
                "validation": {
                    "relative_ranking": {
                        "macro_spearman": 0.8,
                        "macro_pairwise_accuracy": 1.0,
                        "pairwise_accuracy": 0.9,
                    }
                }
            },
        ]

        aggregate = _aggregate(runs, METRICS["feelingblue"])
        summary = aggregate["validation"]["relative_ranking"]

        self.assertAlmostEqual(summary["macro_spearman"]["mean"], 0.6)
        self.assertAlmostEqual(summary["macro_spearman"]["std"], 0.2828427124)

    def test_seed_configuration_defaults_to_five_and_accepts_overrides(self):
        self.assertEqual(
            _configured_training_seeds(""),
            (42, 43, 44, 45, 46),
        )
        self.assertEqual(_configured_training_seeds("42"), (42,))
        self.assertEqual(_configured_training_seeds("3,7"), (3, 7))
        self.assertEqual(_parse_seeds("9"), [9])

    def test_single_run_aggregation_has_no_claimed_standard_deviation(self):
        run = {
            "validation": {
                "relative_ranking": {
                    "macro_spearman": 0.7,
                    "macro_pairwise_accuracy": 0.8,
                    "pairwise_accuracy": 0.9,
                }
            }
        }

        aggregate = _aggregate([run], METRICS["feelingblue"])

        summary = aggregate["validation"]["relative_ranking"]
        self.assertEqual(summary["macro_spearman"]["mean"], 0.7)
        self.assertIsNone(summary["macro_spearman"]["std"])


if __name__ == "__main__":
    unittest.main()
