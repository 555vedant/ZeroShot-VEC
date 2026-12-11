import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.evaluate_multiple_runs import (
    METRICS,
    _aggregate,
    main,
    _print_final_metrics,
)
from src.train import _try_resume_training
from utils.config import Config


class MultipleRunSummaryTests(unittest.TestCase):
    def test_main_trains_every_seed_before_starting_evaluation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_file = root / "scores.csv"
            source_file.write_text("emotion,score\n", encoding="utf-8")
            output_dir = root / "runs"
            commands = []

            def record_command(script_path, env):
                commands.append((Path(script_path).name, env["RUN_SEED"]))

            def read_results(path):
                if Path(path).name == "evaluation_results.json":
                    return {
                        "relative_ranking": {
                            "macro_spearman": 0.6,
                            "macro_pairwise_accuracy": 0.8,
                            "pairwise_accuracy": 0.75,
                        }
                    }
                raise AssertionError(f"Unexpected result file: {path}")

            output = io.StringIO()
            with (
                patch.object(Config, "TRAINING_SEEDS", (42, 43)),
                patch.object(Config, "DATASET_NAME", "feelingblue"),
                patch.object(Config, "IS_KAGGLE", False),
                patch.object(Config, "WORK_DIR", root),
                patch.object(Config, "FEELINGBLUE_SCORE_FILE", source_file),
                patch.object(Config, "FEELINGBLUE_IMAGE_DIR", root / "images"),
                patch.object(Config, "SPLIT_SEED", 42),
                patch.object(Config, "CLASS_WEIGHT_POWER", 0.5),
                patch.object(Config, "CLASS_WEIGHT_MAX", 4.0),
                patch.object(sys, "argv", [
                    "evaluate_multiple_runs.py",
                    "--output-dir",
                    str(output_dir),
                ]),
                patch("src.evaluate_multiple_runs._run_command", side_effect=record_command),
                patch("src.evaluate_multiple_runs._read_json", side_effect=read_results),
                redirect_stdout(output),
            ):
                main()

            self.assertEqual(
                commands,
                [
                    ("train.py", "42"),
                    ("train.py", "43"),
                    ("evaluate.py", "42"),
                    ("evaluate.py", "43"),
                ],
            )
            self.assertIn("Final evaluation metrics across 2 seed(s)", output.getvalue())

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
