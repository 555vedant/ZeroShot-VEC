import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.evaluate_multiple_runs import (
    METRICS,
    _aggregate,
    _print_final_metrics,
)
from src.train import _try_resume_training
from utils.config import Config


class MultipleRunSummaryTests(unittest.TestCase):
    def test_prints_per_seed_metrics_and_aggregate_without_report_files(self):
        runs = [
            {
                "seed": 42,
                "validation": {
                    "relative_ranking": {
                        "macro_spearman": 0.5,
                        "macro_pairwise_accuracy": 0.8,
                        "pairwise_accuracy": 0.75,
                    }
                },
            },
            {
                "seed": 43,
                "validation": {
                    "relative_ranking": {
                        "macro_spearman": 0.7,
                        "macro_pairwise_accuracy": 0.9,
                        "pairwise_accuracy": 0.85,
                    }
                },
            },
        ]
        aggregate = _aggregate(runs, METRICS["feelingblue"])
        output = io.StringIO()

        with redirect_stdout(output):
            _print_final_metrics(runs, aggregate, METRICS["feelingblue"])

        report = output.getvalue()
        self.assertIn("seed 42", report)
        self.assertIn("seed 43", report)
        self.assertIn("Mean ± Std", report)
        self.assertIn("85.00% ± 7.07%", report)
        self.assertIn("Macro Spearman", report)

    def test_checkpoint_past_total_epoch_budget_starts_a_fresh_run(self):
        stale_checkpoint = {
            "model_state_dict": {},
            "epoch": 8,
            "split_signature": "current-split",
        }
        model = unittest.mock.Mock()

        with (
            patch("src.train._checkpoint_candidates", return_value=[Path("old.pt")]),
            patch("src.train.torch.load", return_value=stale_checkpoint) as load_checkpoint,
            patch.object(Config, "EPOCHS", 5),
            patch.object(Config, "RESUME_ADDITIONAL_EPOCHS", False),
            redirect_stdout(io.StringIO()) as output,
        ):
            start_epoch, best_loss = _try_resume_training(
                model,
                unittest.mock.Mock(),
                scaler=None,
                device="cpu",
                expected_split_signature="current-split",
            )

        self.assertEqual(start_epoch, 0)
        self.assertEqual(best_loss, float("inf"))
        load_checkpoint.assert_called_once()
        model.load_checkpoint_state_dict.assert_not_called()
        self.assertIn("Starting fresh.", output.getvalue())


if __name__ == "__main__":
    unittest.main()
