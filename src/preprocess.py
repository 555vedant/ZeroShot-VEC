import json
import ast
import shutil
import pandas as pd
import re
from pathlib import Path
from collections import defaultdict
import kagglehub
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.datasets.common import format_emotion_prompt, normalize_emotion_text
from utils.config import Config


# CONFIG
TOP_K = 2
MAX_IMAGES = 40000   
MAX_ROWS = 40000
CLEAN_KAGGLE_CACHE = False

PROMPT_TEMPLATE = "a painting that evokes {}"
EMOTIONS = [
    "amusement",
    "anger",
    "awe",
    "contentment",
    "disgust",
    "excitement",
    "fear",
    "sadness",
    "something_else",
]


def _find_file(root: Path, name: str) -> Path:
    direct = root / name
    if direct.exists():
        return direct

    matches = list(root.rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not find '{name}' under {root}")
    return matches[0]


def get_dataset_roots():
    wikiart_root = Config.BASE_PATH
    artemis_root = Config.ARTEMIS_PATH

    if wikiart_root.exists() and artemis_root.exists():
        print("Using dataset paths from Config")
        print("WikiArt path:", wikiart_root)
        print("ArtEmis path:", artemis_root)
        return wikiart_root, artemis_root

    print("Config paths not found. Downloading via kagglehub...")
    wikiart_path = Path(kagglehub.dataset_download("steubk/wikiart"))
    artemis_path = Path(kagglehub.dataset_download("samamostafa03/artemis-dataset"))

    print("WikiArt path:", wikiart_path)
    print("ArtEmis path:", artemis_path)
    return wikiart_path, artemis_path


def _emoart_annotation_records(payload):
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        nested_records = payload.get("annotations")
        if isinstance(nested_records, list):
            records = nested_records
        elif "image_path" in payload:
            records = [payload]
        else:
            records = list(payload.values())
    else:
        raise ValueError("EmoArt Annotation.json must contain a JSON list or object.")

    records = [record for record in records if isinstance(record, dict)]
    if not records:
        raise ValueError("No annotation objects were found in EmoArt Annotation.json.")
    return records


def _path_key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _resolve_emoart_image(image_value, image_root, paths_by_name):
    image_root = Path(image_root).resolve()
    normalized = str(image_value or "").strip().replace("\\", "/")
    if not normalized:
        return None, False

    parts = [part for part in normalized.split("/") if part and part != "."]
    while parts and parts[0].casefold() in {"images", "image"}:
        parts.pop(0)
    direct_path = image_root.joinpath(*parts)
    if direct_path.is_file():
        return direct_path.resolve(), False

    basename_matches = paths_by_name.get(Path(normalized).name.casefold(), [])
    if len(basename_matches) == 1:
        return basename_matches[0], False

    target_parts = tuple(_path_key(part) for part in parts if _path_key(part))
    for suffix_length in range(min(len(target_parts), 5), 0, -1):
        target_suffix = target_parts[-suffix_length:]
        matches = [
            path
            for path in basename_matches
            if tuple(
                _path_key(part)
                for part in path.relative_to(image_root).parts[-suffix_length:]
            )
            == target_suffix
        ]
        if len(matches) == 1:
            return matches[0], False
        if len(matches) > 1:
            return None, True

    return None, len(basename_matches) > 1


def build_emoart_pairs(annotation_file, image_dir):
    annotation_file = Path(annotation_file)
    image_root = Path(image_dir).resolve()
    if not annotation_file.is_file():
        raise FileNotFoundError(f"EmoArt annotation file not found: {annotation_file}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"EmoArt image directory not found: {image_root}")

    with annotation_file.open("r", encoding="utf-8") as file:
        annotations = _emoart_annotation_records(json.load(file))

    print(f"Indexing extracted EmoArt images under {image_root}...", flush=True)
    supported_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    image_paths = []
    for path in image_root.rglob("*"):
        if path.suffix.casefold() not in supported_extensions or not path.is_file():
            continue
        image_paths.append(path.resolve())
        if len(image_paths) % 10000 == 0:
            print(f"Indexed {len(image_paths):,} EmoArt images...", flush=True)
    image_paths.sort()
    if not image_paths:
        raise RuntimeError(f"No supported EmoArt images found under {image_root}")
    print(f"Found {len(image_paths):,} supported EmoArt images.", flush=True)

    paths_by_name = defaultdict(list)
    for path in image_paths:
        paths_by_name[path.name.casefold()].append(path)

    pair_records = {}
    missing_images = 0
    ambiguous_images = 0
    missing_emotions = 0
    for index, annotation in enumerate(annotations, start=1):
        if index % 10000 == 0:
            print(
                f"Matched {index:,}/{len(annotations):,} EmoArt annotations...",
                flush=True,
            )
        description = annotation.get("description")
        if not isinstance(description, dict):
            description = {}
        third_section = description.get("third_section")
        if not isinstance(third_section, dict):
            third_section = {}
        emotion_value = third_section.get(
            "dominant_emotion",
            annotation.get("dominant_emotion", ""),
        )
        emotion = (
            normalize_emotion_text(emotion_value)
            if isinstance(emotion_value, str)
            else ""
        )
        image_value = annotation.get("image_path", annotation.get("image", ""))
        if not emotion:
            missing_emotions += 1
            continue

        image_path, is_ambiguous = _resolve_emoart_image(
            image_value,
            image_root,
            paths_by_name,
        )
        if image_path is None:
            if is_ambiguous:
                ambiguous_images += 1
            else:
                missing_images += 1
            continue

        relative_path = image_path.relative_to(image_root.resolve()).as_posix()
        key = (str(image_path), emotion)
        pair_records[key] = {
            "image": str(image_path),
            "image_rel": relative_path,
            "text": format_emotion_prompt(emotion),
            "emotion": emotion,
        }

    pairs = list(pair_records.values())
    if not pairs:
        raise RuntimeError(
            "No EmoArt annotation/image pairs were matched. Check the annotation "
            "paths, extracted image directory, and dominant_emotion fields."
        )

    return pairs, {
        "annotations": len(annotations),
        "pairs": len(pairs),
        "images": len({record["image"] for record in pairs}),
        "missing_images": missing_images,
        "ambiguous_images": ambiguous_images,
        "missing_emotions": missing_emotions,
    }


def preprocess_emoart():
    pairs, stats = build_emoart_pairs(
        Config.EMOART_ANNOTATION_FILE,
        Config.EMOART_IMAGE_DIR,
    )
    Config.DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with Config.DATA_FILE.open("w", encoding="utf-8") as file:
        json.dump(pairs, file)
    print(
        "EmoArt manifest created | "
        f"annotations={stats['annotations']} | pairs={stats['pairs']} | "
        f"images={stats['images']} | missing_images={stats['missing_images']} | "
        f"ambiguous_images={stats['ambiguous_images']} | "
        f"missing_emotions={stats['missing_emotions']}"
    )
    print(f"Saved to: {Config.DATA_FILE}")
    return Config.DATA_FILE


# IMAGE INDEX (USING classes.csv)
def build_image_index(wikiart_root):
    csv_path = _find_file(wikiart_root, "classes.csv")
    data_root = csv_path.parent

    df = pd.read_csv(csv_path)

    image_map = {}

    for i, row in df.iterrows():
        if i >= MAX_IMAGES:
            break

        file_path = str(row["filename"]).replace("\\", "/")
        full_path = data_root / file_path

        if not full_path.exists():
            continue

        key = Path(file_path).stem.lower()
        image_map[key] = {
            "abs_path": str(full_path.resolve()),
            "rel_path": file_path,
        }

    print(f"Indexed {len(image_map)} images")
    return image_map


# LOAD ARTEMIS CSV
def load_artemis_csv(artemis_root):
    csv_path = _find_file(artemis_root, "image-emotion-histogram.csv")
    df = pd.read_csv(csv_path)
    print("CSV loaded:", csv_path)
    return df


# PARSE EMOTIONS
def get_top_emotions(row, k=2):
    hist = ast.literal_eval(row["emotion_histogram"])
    if not hist or k <= 0:
        return []
    ranked = sorted(range(min(len(hist), len(EMOTIONS))), key=lambda i: hist[i], reverse=True)
    cutoff = hist[ranked[min(k, len(ranked)) - 1]]
    # Keep tied human annotations at the top-k boundary instead of arbitrarily
    # discarding valid positive emotions.
    return [EMOTIONS[i] for i in ranked if hist[i] >= cutoff and hist[i] > 0]


# PREPROCESSING
def preprocess():
    if Config.DATASET_NAME == "emoart":
        return preprocess_emoart()
    if Config.DATASET_NAME != "artemis":
        raise RuntimeError(
            f"Unsupported dataset for preprocessing: {Config.DATASET_NAME}"
        )

    wikiart_root, artemis_root = get_dataset_roots()

    print("Building image index using classes.csv...")
    image_map = build_image_index(wikiart_root)

    print("Loading ArtEmis CSV...")
    df = load_artemis_csv(artemis_root)

    # Reduce dataset size but do not request more rows than available.
    sample_n = min(MAX_ROWS, len(df))
    df = df.sample(n=sample_n, random_state=42)

    ID_COL = "painting"

    pairs = []
    skipped = 0
    matched = 0

    print("Creating pairs...")

    for _, row in df.iterrows():
        image_id = str(row[ID_COL]).lower()

        if image_id not in image_map:
            skipped += 1
            continue

        matched += 1
        image_info = image_map[image_id]

        emotions = get_top_emotions(row, TOP_K)

        for emotion in emotions:
            pairs.append({
                "image": image_info["abs_path"],
                "image_rel": image_info["rel_path"],
                "text": PROMPT_TEMPLATE.format(emotion)
            })

    print(f"Matched: {matched}")
    print(f"Skipped: {skipped}")
    print(f"Total pairs: {len(pairs)}")

    Config.DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(Config.DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(pairs, f)

    print("Saved to:", Config.DATA_FILE)

    if CLEAN_KAGGLE_CACHE:
        cache_path = Path.home() / ".cache" / "kagglehub"
        print(f"Cleaning dataset cache at: {cache_path}")
        shutil.rmtree(cache_path, ignore_errors=True)
        print("Cache cleaned")


if __name__ == "__main__":
    preprocess()
