import torch

from utils.config import Config


_processor = None


def get_processor():
    global _processor
    if _processor is None:
        from transformers import CLIPProcessor

        _processor = CLIPProcessor.from_pretrained(Config.MODEL_NAME, use_fast=True)
    return _processor

PROMPT_PREFIX = "a painting that evokes "


def normalize_emotion_text(text):
    value = str(text).strip().lower()
    if value.startswith(PROMPT_PREFIX):
        return value[len(PROMPT_PREFIX):].strip()
    return value


def format_emotion_prompt(emotion):
    return f"{PROMPT_PREFIX}{str(emotion).strip().lower()}"


def format_emotion_prompts(emotion):
    value = str(emotion).strip().lower()
    templates = getattr(Config, "PROMPT_TEMPLATES", None)
    prompts = (
        [template.format(emotion=value) for template in templates]
        if templates
        else [format_emotion_prompt(value)]
    )
    description = getattr(Config, "EMOTION_DESCRIPTIONS", {}).get(value)
    if description:
        prompts.append(description)
    return list(dict.fromkeys(prompts))


def collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None

    images = [item["image"] for item in batch]
    texts = [item["text"] for item in batch]
    emotions = [item.get("emotion") for item in batch]
    image_keys = [item.get("image_key") for item in batch]
    scores = [item.get("score") for item in batch]
    inputs = get_processor()(
        text=texts,
        images=images,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=Config.TEXT_MAX_LENGTH,
    )
    inputs["raw_texts"] = texts
    inputs["raw_emotions"] = emotions
    inputs["image_keys"] = image_keys
    if all(score is not None for score in scores):
        inputs["raw_scores"] = torch.tensor(scores, dtype=torch.float32)
    return inputs
