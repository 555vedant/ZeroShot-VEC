import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset

from utils.config import Config
from utils.helpers import resolve_project_path


class FeelingBlueDataset(Dataset):
    task_type = "relative_ranking"

    def __init__(
        self,
        split="train",
        val_ratio=0.2,
        split_seed=42,
        score_file=None,
        image_dir=None,
    ):
        if split not in {"train", "val", "all"}:
            raise ValueError("split must be one of: train, val, all")

        self.score_file = resolve_project_path(
            score_file or Config.FEELINGBLUE_SCORE_FILE
        )
        self.image_dir = resolve_project_path(
            image_dir or Config.FEELINGBLUE_IMAGE_DIR
        )
        if not self.score_file.is_file():
            raise FileNotFoundError(
                f"FeelingBlue score CSV not found: {self.score_file}. "
                "Set Config.FEELINGBLUE_SCORE_FILE."
            )
        if not self.image_dir.is_dir():
            raise FileNotFoundError(
                f"FeelingBlue image directory not found: {self.image_dir}. "
                "Set Config.FEELINGBLUE_IMAGE_DIR."
            )

        records = self._read_records()
        all_image_keys = sorted({record["image_key"] for record in records})
        if len(all_image_keys) < 2:
            raise ValueError("FeelingBlue needs at least two distinct images to split.")

        rng = random.Random(int(split_seed))
        shuffled_keys = list(all_image_keys)
        rng.shuffle(shuffled_keys)
        ratio = max(0.0, min(1.0, float(val_ratio)))
        val_count = max(1, min(len(shuffled_keys) - 1, round(len(shuffled_keys) * ratio)))
        val_keys = set(shuffled_keys[:val_count])
        selected_keys = (
            set(all_image_keys)
            if split == "all"
            else val_keys
            if split == "val"
            else set(all_image_keys) - val_keys
        )

        self.data = [record for record in records if record["image_key"] in selected_keys]
        self.emotions = sorted({record["emotion"] for record in self.data})
        self.image_to_emotions = defaultdict(set)
        self.emotion_frequency = defaultdict(int)
        for record in self.data:
            self.image_to_emotions[record["image_key"]].add(record["emotion"])
            self.emotion_frequency[record["emotion"]] += 1
        self.image_to_emotions = dict(self.image_to_emotions)
        self.valid_count = len(self.data)
        self.augment = split == "train"
        self.split = split
        self.split_seed = int(split_seed)
        self.val_ratio = ratio
        self.split_signature = self._make_split_signature(
            records, all_image_keys, val_keys
        )

    def _read_records(self):
        required_columns = {"emotion", "image_id", "filename", "score"}
        records = []
        seen_pairs = set()
        missing_images = []
        image_index = None

        with self.score_file.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            columns = set(reader.fieldnames or [])
            missing_columns = required_columns - columns
            if missing_columns:
                raise ValueError(
                    "FeelingBlue score CSV is missing required columns: "
                    + ", ".join(sorted(missing_columns))
                )

            for line_number, row in enumerate(reader, start=2):
                emotion = (row.get("emotion") or "").strip().lower()
                image_key = (row.get("image_id") or "").strip()
                filename = (row.get("filename") or "").strip()
                if not emotion or not image_key or not filename:
                    raise ValueError(
                        f"Empty emotion, image_id, or filename on CSV line {line_number}."
                    )

                try:
                    score = float(row["score"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid FeelingBlue score on CSV line {line_number}."
                    ) from error
                if not math.isfinite(score) or not -1.0 <= score <= 1.0:
                    raise ValueError(
                        f"FeelingBlue score must be finite and between -1 and 1 "
                        f"(CSV line {line_number})."
                    )

                pair_key = (image_key, emotion)
                if pair_key in seen_pairs:
                    raise ValueError(
                        f"Duplicate FeelingBlue image/emotion row on CSV line {line_number}: "
                        f"{image_key}, {emotion}."
                    )
                seen_pairs.add(pair_key)

                image_path = self.image_dir / filename
                if not image_path.is_file():
                    image_path = self.image_dir / Path(filename).name
                if not image_path.is_file():
                    if image_index is None:
                        image_index = defaultdict(list)
                        for candidate in self.image_dir.rglob("*"):
                            if candidate.is_file():
                                image_index[candidate.name].append(candidate)
                    matches = image_index.get(Path(filename).name, [])
                    if len(matches) == 1:
                        image_path = matches[0]
                    elif len(matches) > 1:
                        raise ValueError(
                            f"Ambiguous FeelingBlue image filename {filename!r}; "
                            "place the intended image directly under FEELINGBLUE_IMAGE_DIR."
                        )
                    else:
                        missing_images.append((line_number, filename))
                        continue

                templates = getattr(Config, "PROMPT_TEMPLATES", ())
                prompt = (
                    templates[0].format(emotion=emotion)
                    if templates
                    else f"a painting that evokes {emotion}"
                )
                records.append(
                    {
                        "image": str(image_path),
                        "image_rel": filename,
                        "image_resolved": str(image_path.resolve()),
                        "image_key": image_key,
                        "emotion": emotion,
                        "text": prompt,
                        "score": score,
                    }
                )

        if missing_images:
            examples = ", ".join(
                f"line {line}: {name}" for line, name in missing_images[:5]
            )
            raise FileNotFoundError(
                f"{len(missing_images)} FeelingBlue images from the score CSV "
                f"could not be found under {self.image_dir}. Examples: {examples}"
            )
        if not records:
            raise ValueError(f"No FeelingBlue records found in {self.score_file}.")
        return records

    def _make_split_signature(self, records, image_keys, val_keys):
        payload = {
            "dataset": "feelingblue",
            "score_file": str(self.score_file),
            "image_dir": str(self.image_dir),
            "split_seed": self.split_seed,
            "val_ratio": self.val_ratio,
            "image_keys": image_keys,
            "validation_image_keys": sorted(val_keys),
            "labels": sorted(
                (
                    record["image_key"],
                    record["emotion"],
                    record["score"],
                    record["image_rel"],
                )
                for record in records
            ),
        }
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        record = self.data[index]
        try:
            with Image.open(record["image_resolved"]) as image_file:
                image = image_file.convert("RGB")
            if self.augment:
                if random.random() < 0.5:
                    image = ImageOps.mirror(image)
                image = ImageEnhance.Color(image).enhance(random.uniform(0.92, 1.08))
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.94, 1.06))
        except (OSError, ValueError):
            return None

        return {
            "image": image,
            "text": record["text"],
            "emotion": record["emotion"],
            "image_key": record["image_key"],
            "score": record["score"],
        }


def relative_ranking_loss(logits, emotions, scores):
    logits = logits.reshape(-1).float()
    scores = torch.as_tensor(scores, dtype=torch.float32, device=logits.device)
    if logits.numel() != len(emotions) or logits.numel() != scores.numel():
        raise ValueError("Logits, emotions, and FeelingBlue scores must have equal lengths.")

    groups = defaultdict(list)
    for index, emotion in enumerate(emotions):
        groups[emotion].append(index)

    left_indices = []
    right_indices = []
    directions = []
    weights = []
    score_values = scores.detach().tolist()
    for indices in groups.values():
        for left, right in combinations(indices, 2):
            difference = score_values[left] - score_values[right]
            if difference == 0:
                continue
            left_indices.append(left)
            right_indices.append(right)
            directions.append(1.0 if difference > 0 else -1.0)
            weights.append(abs(difference))

    if not left_indices:
        return logits.sum() * 0.0

    left = torch.tensor(left_indices, dtype=torch.long, device=logits.device)
    right = torch.tensor(right_indices, dtype=torch.long, device=logits.device)
    direction = torch.tensor(directions, dtype=logits.dtype, device=logits.device)
    weight = torch.tensor(weights, dtype=logits.dtype, device=logits.device)
    pair_losses = F.softplus(-direction * (logits[left] - logits[right]))
    return (pair_losses * weight).sum() / weight.sum()


def _average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def _correlation(left, right):
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    covariance = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right)
    )
    left_variance = sum((value - left_mean) ** 2 for value in left)
    right_variance = sum((value - right_mean) ** 2 for value in right)
    denominator = math.sqrt(left_variance * right_variance)
    return covariance / denominator if denominator else None


def relative_ranking_metrics(records):
    by_emotion = defaultdict(lambda: {"scores": [], "predictions": []})
    for emotion, score, prediction in records:
        score = float(score)
        prediction = float(prediction)
        if not math.isfinite(score) or not math.isfinite(prediction):
            raise ValueError("FeelingBlue evaluation received a non-finite score.")
        by_emotion[emotion]["scores"].append(score)
        by_emotion[emotion]["predictions"].append(prediction)

    per_emotion = {}
    correlations = []
    pairwise_accuracies = []
    total_pairs = 0
    correct_pairs = 0.0

    for emotion, values in sorted(by_emotion.items()):
        targets = values["scores"]
        predictions = values["predictions"]
        spearman = (
            _correlation(_average_ranks(targets), _average_ranks(predictions))
            if len(targets) >= 2
            else None
        )
        emotion_pairs = 0
        emotion_correct = 0.0
        for left, right in combinations(range(len(targets)), 2):
            target_difference = targets[left] - targets[right]
            if target_difference == 0:
                continue
            prediction_difference = predictions[left] - predictions[right]
            emotion_pairs += 1
            if prediction_difference == 0:
                emotion_correct += 0.5
            elif prediction_difference * target_difference > 0:
                emotion_correct += 1.0

        pairwise_accuracy = (
            emotion_correct / emotion_pairs if emotion_pairs else None
        )
        per_emotion[emotion] = {
            "samples": len(targets),
            "spearman": spearman,
            "pairwise_accuracy": pairwise_accuracy,
            "compared_pairs": emotion_pairs,
        }
        if spearman is not None:
            correlations.append(spearman)
        if pairwise_accuracy is not None:
            pairwise_accuracies.append(pairwise_accuracy)
        total_pairs += emotion_pairs
        correct_pairs += emotion_correct

    if not per_emotion:
        raise ValueError("No FeelingBlue predictions were available for evaluation.")
    if not pairwise_accuracies:
        raise ValueError("No non-tied FeelingBlue score pairs were available to compare.")

    return {
        "macro_spearman": (
            sum(correlations) / len(correlations) if correlations else None
        ),
        "macro_pairwise_accuracy": (
            sum(pairwise_accuracies) / len(pairwise_accuracies)
        ),
        "pairwise_accuracy": correct_pairs / total_pairs,
        "compared_pairs": total_pairs,
        "per_emotion": per_emotion,
    }
