import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.datasets.wikiart.dataset import ArtDataset
from src.preprocess import build_emoart_pairs
from utils.config import Config


class EmoArtPreprocessingTests(unittest.TestCase):
    def test_builds_emotion_pairs_from_nested_annotations_and_extracted_images(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_dir = root / "images"
            extracted_dir = image_dir / "Color_Field_Painting"
            extracted_dir.mkdir(parents=True)
            image_path = extracted_dir / "painting_001.jpg"
            Image.new("RGB", (4, 4), color=(100, 20, 30)).save(image_path)
            duplicate_name_path = image_dir / "Lyrical_Abstraction" / image_path.name
            duplicate_name_path.parent.mkdir(parents=True)
            Image.new("RGB", (4, 4), color=(20, 100, 30)).save(duplicate_name_path)
            annotation_file = root / "Annotation.json"
            annotation_file.write_text(
                json.dumps(
                    [
                        {
                            "request_id": "Color_Field_Painting_request-1",
                            "description": {
                                "third_section": {
                                    "dominant_emotion": "Joy",
                                    "emotional_valence": "Positive",
                                }
                            },
                            "image_path": (
                                "Images\\Color Field Painting\\painting_001.jpg"
                            ),
                        }
                    ]
                ),
                encoding="utf-8",
            )

            pairs, stats = build_emoart_pairs(annotation_file, image_dir)

            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0]["emotion"], "joy")
            self.assertEqual(pairs[0]["text"], "a painting that evokes joy")
            self.assertEqual(Path(pairs[0]["image"]), image_path.resolve())
            self.assertEqual(stats["images"], 1)
            self.assertEqual(stats["missing_images"], 0)

            manifest_file = root / "emoart_pairs.json"
            manifest_file.write_text(json.dumps(pairs), encoding="utf-8")
            with patch.object(Config, "DATA_FILE", manifest_file):
                dataset = ArtDataset(split="all")
                sample = dataset[0]

            self.assertEqual(dataset.emotions, ["joy"])
            self.assertEqual(sample["emotion"], "joy")

    def test_reports_annotations_without_extracted_images(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_dir = root / "images"
            image_dir.mkdir()
            Image.new("RGB", (4, 4), color=(100, 20, 30)).save(
                image_dir / "unreferenced.jpg"
            )
            annotation_file = root / "Annotation.json"
            annotation_file.write_text(
                json.dumps(
                    [
                        {
                            "description": {
                                "third_section": {"dominant_emotion": "Calm"}
                            },
                            "image_path": "Images\\Abstract Art\\missing.jpg",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "No EmoArt annotation/image pairs"):
                build_emoart_pairs(annotation_file, image_dir)


if __name__ == "__main__":
    unittest.main()
