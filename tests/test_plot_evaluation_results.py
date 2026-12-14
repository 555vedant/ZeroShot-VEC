import json
import tempfile
import unittest
from pathlib import Path

from src.plot_evaluation_results import (
    ARTEMIS_CLASSIFICATION_METRICS,
    _load_runs,
    _metric_summary,
    _plot_artemis_metrics,
)


class PlotEvaluationResultsTests(unittest.TestCase):
    def test_loads_complete_artemis_seed_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            results_dir = run_dir / "seed_42" / "results"
            results_dir.mkdir(parents=True)
            validation = {
                "pair_matching": {
                    "accuracy": 0.7,
                    "precision": 0.6,
                    "recall": 0.8,
                    "f1": 0.68,
                    "auroc": 0.75,
                },
                "ranking": {"hit_at_1": 0.5, "hit_at_3": 0.9, "mrr": 0.7},
            }
            zero_shot = validation
            (results_dir / "evaluation_results.json").write_text(
                json.dumps(validation), encoding="utf-8"
            )
            (results_dir / "zero_shot_evaluation_results.json").write_text(
                json.dumps(zero_shot), encoding="utf-8"
            )

            runs = _load_runs(run_dir, "artemis")

        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["seed"], 42)
        self.assertEqual(runs[0]["validation"]["pair_matching"]["f1"], 0.68)

    def test_keeps_validation_results_when_zero_shot_file_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            results_dir = Path(temp_dir) / "seed_42" / "results"
            results_dir.mkdir(parents=True)
            validation = {
                "pair_matching": {
                    "accuracy": 0.7,
                    "precision": 0.6,
                    "recall": 0.8,
                    "f1": 0.68,
                    "auroc": 0.75,
                },
                "ranking": {"hit_at_1": 0.5, "hit_at_3": 0.9, "mrr": 0.7},
            }
            (results_dir / "evaluation_results.json").write_text(
                json.dumps(validation), encoding="utf-8"
            )

            runs = _load_runs(Path(temp_dir), "artemis")

        self.assertEqual(len(runs), 1)
        self.assertIsNone(runs[0]["zero_shot"])

    def test_loads_every_seed_with_validation_results_by_default(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            for seed in (42, 43, 46):
                results_dir = run_dir / f"seed_{seed}" / "results"
                results_dir.mkdir(parents=True)
                (results_dir / "evaluation_results.json").write_text(
                    json.dumps({"pair_matching": {"f1": seed / 100}}),
                    encoding="utf-8",
                )
            (run_dir / "seed_44").mkdir()

            runs = _load_runs(run_dir, "artemis")

        self.assertEqual([run["seed"] for run in runs], [42, 43, 46])

    def test_aggregates_metrics_across_all_five_seeds(self):
        runs = [
            {
                "seed": seed,
                "validation": {"pair_matching": {"f1": score}},
            }
            for seed, score in zip((42, 43, 44, 45, 46), (0.5, 0.6, 0.7, 0.8, 0.9))
        ]

        summary = _metric_summary(runs, "validation", ("pair_matching", "f1"))

        self.assertEqual(summary["values"], [0.5, 0.6, 0.7, 0.8, 0.9])
        self.assertAlmostEqual(summary["mean"], 0.7)
        self.assertAlmostEqual(summary["std"], 0.158113883, places=7)

    def test_requires_result_files_for_each_expected_seed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            results_dir = Path(temp_dir) / "seed_42" / "results"
            results_dir.mkdir(parents=True)
            (results_dir / "evaluation_results.json").write_text(
                json.dumps({"pair_matching": {"f1": 0.7}}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(FileNotFoundError, "43, 44"):
                _load_runs(Path(temp_dir), "artemis", expected_seeds=(42, 43, 44))

    def test_exports_png_and_pdf(self):
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            runs = [
                {
                    "seed": 42,
                    "validation": {
                        "pair_matching": {
                            "accuracy": 0.7,
                            "precision": 0.6,
                            "recall": 0.8,
                            "f1": 0.68,
                            "auroc": 0.75,
                        }
                    },
                    "zero_shot": None,
                }
            ]
            _plot_artemis_metrics(
                runs,
                ARTEMIS_CLASSIFICATION_METRICS,
                output_dir,
                "classification",
                "Classification",
            )
            plt.close("all")

            self.assertTrue((output_dir / "classification.png").is_file())
            self.assertTrue((output_dir / "classification.pdf").is_file())


if __name__ == "__main__":
    unittest.main()
