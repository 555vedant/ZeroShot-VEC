import tempfile
import unittest
from pathlib import Path

from utils.config import find_emoart_paths


class EmoArtPathDiscoveryTests(unittest.TestCase):
    def test_discovers_annotation_and_images_at_dataset_root(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "emoart"
            image_dir = root / "images"
            image_dir.mkdir(parents=True)
            annotation_file = root / "Annotation.json"
            annotation_file.touch()

            paths = find_emoart_paths([root])

            self.assertEqual(paths, (root, annotation_file, image_dir))

    def test_discovers_nested_annotation_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "mounted-input"
            dataset_root = root / "emoart-data"
            image_dir = dataset_root / "images"
            annotation_dir = dataset_root / "metadata"
            image_dir.mkdir(parents=True)
            annotation_dir.mkdir()
            annotation_file = annotation_dir / "Annotation.json"
            annotation_file.touch()

            paths = find_emoart_paths([root])

            self.assertEqual(paths, (dataset_root, annotation_file, image_dir))

    def test_reports_multiple_annotation_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for name in ("first", "second"):
                (root / name).mkdir()
                (root / name / "Annotation.json").touch()

            with self.assertRaisesRegex(ValueError, "Multiple Annotation.json"):
                find_emoart_paths([root])

    def test_returns_none_when_annotation_file_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            self.assertIsNone(find_emoart_paths([Path(temporary_directory)]))


if __name__ == "__main__":
    unittest.main()
