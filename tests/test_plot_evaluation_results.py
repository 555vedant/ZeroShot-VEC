import json
import tempfile
import unittest
from pathlib import Path

from src.plot_evaluation_results import _load_runs, _plot_artemis_metrics
from src.plot_evaluation_results import ARTEMIS_CLASSIFICATION_METRICS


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
                    "zero_shot": {
                        "pair_matching": {
                            "accuracy": 0.6,
                            "precision": 0.55,
                            "recall": 0.7,
                            "f1": 0.62,
                            "auroc": 0.65,
                        }
                    },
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
