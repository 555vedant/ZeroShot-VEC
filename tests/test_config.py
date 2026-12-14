import tempfile
import unittest
from pathlib import Path

from utils.config import _find_kaggle_feelingblue_paths


class KaggleFeelingBluePathTests(unittest.TestCase):
    def test_discovers_score_file_and_sibling_image_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_dir = Path(temporary_directory)
            corpus_dir = input_dir / "feelingblue-data" / "corpora"
            score_file = corpus_dir / "feelingblue_relative_scores.csv"
            image_dir = corpus_dir / "wikiart"
            image_dir.mkdir(parents=True)
            score_file.write_text("emotion,image_id,filename,score\n", encoding="utf-8")

            paths = _find_kaggle_feelingblue_paths(input_dir)

            self.assertEqual(paths, (score_file, image_dir))

    def test_ambiguous_score_files_require_explicit_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_dir = Path(temporary_directory)
            for dataset_name in ("dataset-a", "dataset-b"):
                corpus_dir = input_dir / dataset_name / "corpora"
                corpus_dir.mkdir(parents=True)
                (corpus_dir / "feelingblue_relative_scores.csv").touch()

            with self.assertRaisesRegex(ValueError, "Multiple FeelingBlue score files"):
                _find_kaggle_feelingblue_paths(input_dir)

    def test_returns_none_when_score_file_is_not_mounted(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            self.assertIsNone(
                _find_kaggle_feelingblue_paths(Path(temporary_directory))
            )


if __name__ == "__main__":
    unittest.main()
