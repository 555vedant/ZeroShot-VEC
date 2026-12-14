import torch
from PIL import Image
from torch.utils.data import DataLoader

from utils.config import Config
from utils.helpers import resolve_project_path


def move_to_device(batch, device, non_blocking):
    return {key: value.to(device, non_blocking=non_blocking) for key, value in batch.items()}


def make_data_loader(dataset, batch_size):
    from src.datasets.common import collate_fn

    num_workers = int(getattr(Config, "NUM_WORKERS", 2))
    pin_memory = bool(getattr(Config, "PIN_MEMORY", True)) and torch.cuda.is_available()
    persistent_workers = (
        bool(getattr(Config, "PERSISTENT_WORKERS", True)) and num_workers > 0
    )

    kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "collate_fn": collate_fn,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }

    if num_workers > 0:
        kwargs["prefetch_factor"] = int(getattr(Config, "PREFETCH_FACTOR", 2))

    return DataLoader(dataset, **kwargs)


def select_checkpoint(expected_signature):
    candidates = []
    for configured in (
        getattr(Config, "CHECKPOINT_FILE", None),
        getattr(Config, "TRAINING_CHECKPOINT_FILE", None),
    ):
        if configured is None:
            continue
        path = resolve_project_path(configured)
        if path.exists() and path not in candidates:
            candidates.append(path)

    for path in candidates:
        checkpoint = torch.load(path, map_location="cpu")
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            continue
        if checkpoint.get("split_signature") == expected_signature:
            return path, checkpoint

    available = ", ".join(str(path) for path in candidates) or "none"
    raise RuntimeError(
        "No checkpoint matches the current zero-shot split signature. "
        f"Available checkpoints: {available}. Retrain on the current manifest."
    )


def ranking_metrics(model, dataset, candidate_emotions, device):
    from src.datasets.common import format_emotion_prompts, get_processor
    from src.datasets.wikiart.dataset import resolve_image_path

    processor = get_processor()
    if len(dataset.image_to_emotions) == 0 or len(candidate_emotions) == 0:
        return {"hit_at_1": 0.0, "hit_at_3": 0.0, "mrr": 0.0, "images": 0}

    prompt_groups = [
        format_emotion_prompts(emotion)
        for emotion in candidate_emotions
    ]
    candidate_prompts = [
        prompt for prompts in prompt_groups for prompt in prompts
    ]
    text_inputs = processor(
        text=candidate_prompts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=Config.TEXT_MAX_LENGTH,
    )
    text_inputs = {key: value.to(device) for key, value in text_inputs.items()}

    with torch.no_grad():
        prompt_embeds = model.encode_text(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"],
        )
        text_embeds = []
        offset = 0
        for prompts in prompt_groups:
            next_offset = offset + len(prompts)
            text_embeds.append(prompt_embeds[offset:next_offset].mean(dim=0))
            offset = next_offset
        text_embeds = torch.stack(text_embeds)
        text_embeds = torch.nn.functional.normalize(text_embeds, dim=-1)

    hit_at_1 = 0
    hit_at_3 = 0
    mean_reciprocal_rank = 0.0
    image_count = 0

    for image_key, true_emotions in dataset.image_to_emotions.items():
        image_path = resolve_image_path(image_key)
        if image_path is None:
            continue

        try:
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
        except Exception:
            continue

        inputs = processor(images=image, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            image_embeds = model.encode_images(pixel_values=inputs["pixel_values"])

        scores = (image_embeds @ text_embeds.T).squeeze(0)
        ranked_indices = torch.argsort(scores, descending=True).tolist()
        ranked_emotions = [candidate_emotions[index] for index in ranked_indices]

        image_count += 1
        if ranked_emotions[0] in true_emotions:
            hit_at_1 += 1
        if any(emotion in true_emotions for emotion in ranked_emotions[:3]):
            hit_at_3 += 1

        reciprocal_rank = 0.0
        for rank, emotion in enumerate(ranked_emotions, start=1):
            if emotion in true_emotions:
                reciprocal_rank = 1.0 / rank
                break
        mean_reciprocal_rank += reciprocal_rank

    if image_count == 0:
        return {"hit_at_1": 0.0, "hit_at_3": 0.0, "mrr": 0.0, "images": 0}

    return {
        "hit_at_1": hit_at_1 / image_count,
        "hit_at_3": hit_at_3 / image_count,
        "mrr": mean_reciprocal_rank / image_count,
        "images": image_count,
    }


def binary_metrics(scores, labels, threshold=0.5):
    predictions = (scores >= threshold).long()

    true_positive = ((predictions == 1) & (labels == 1)).sum().item()
    true_negative = ((predictions == 0) & (labels == 0)).sum().item()
    false_positive = ((predictions == 1) & (labels == 0)).sum().item()
    false_negative = ((predictions == 0) & (labels == 1)).sum().item()

    total = labels.numel()
    accuracy = (true_positive + true_negative) / max(total, 1)
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": true_positive,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
    }


def best_f1_threshold(scores, labels):
    candidates = torch.unique(scores.detach().cpu()).tolist()
    candidates = [0.0] + candidates + [1.0]
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in candidates:
        f1 = binary_metrics(scores, labels, threshold)["f1"]
        if f1 > best_f1 or (
            f1 == best_f1
            and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_threshold = float(threshold)
            best_f1 = f1

    return best_threshold, best_f1


def binary_auroc(scores, labels):
    positives = (labels == 1).sum().item()
    negatives = (labels == 0).sum().item()
    if positives == 0 or negatives == 0:
        return float("nan")

    pairs = list(
        zip(
            scores.detach().cpu().tolist(),
            labels.detach().cpu().tolist(),
        )
    )
    pairs.sort(key=lambda item: item[0], reverse=True)

    true_positive = 0
    false_positive = 0
    previous_tpr = 0.0
    previous_fpr = 0.0
    area = 0.0
    index = 0

    while index < len(pairs):
        score = pairs[index][0]
        tied_labels = []
        while index < len(pairs) and pairs[index][0] == score:
            tied_labels.append(pairs[index][1])
            index += 1

        true_positive += sum(label == 1 for label in tied_labels)
        false_positive += sum(label == 0 for label in tied_labels)
        tpr = true_positive / positives
        fpr = false_positive / negatives
        area += (fpr - previous_fpr) * (tpr + previous_tpr) * 0.5
        previous_tpr = tpr
        previous_fpr = fpr

    return area
