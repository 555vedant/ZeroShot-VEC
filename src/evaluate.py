import sys
import torch
from tqdm import tqdm
from pathlib import Path
import random
import json
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.dataset import (
    ArtDataset,
    processor,
    format_emotion_prompt,
    resolve_image_path,
    compute_zero_shot_emotion_split,
    compute_zero_shot_split_signature,
)
from src.model import CLIPFineTuner
from src.inference import calibrate_rejection_thresholds
from src.evaluation_utils import (
    binary_auroc as _auroc,
    best_f1_threshold as _best_threshold,
    binary_metrics as _binary_metrics,
    make_data_loader as _make_loader,
    move_to_device as _move_to_device,
    ranking_metrics as _ranking_metrics,
    select_checkpoint as _select_checkpoint,
)
from utils.config import Config


def _rejection_calibration(model, dataset, candidate_emotions, device):
    candidate_prompts = [format_emotion_prompt(e) for e in candidate_emotions]
    text_inputs = processor(
        text=candidate_prompts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=Config.TEXT_MAX_LENGTH,
    )
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

    with torch.no_grad():
        text_emb = model.encode_text(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"],
        )

    top1_scores = []
    margins = []
    for image_key in dataset.image_to_emotions:
        image_path = resolve_image_path(image_key)
        if image_path is None:
            continue
        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                image_emb = model.encode_images(pixel_values=inputs["pixel_values"])
            scores = torch.sort((image_emb @ text_emb.T).squeeze(0) / Config.TEMPERATURE, descending=True).values
            top1_scores.append(float(scores[0].item()))
            margins.append(float((scores[0] - scores[1]).item()))
        except Exception:
            continue

    return calibrate_rejection_thresholds(top1_scores, margins)


def evaluate():
    if Config.DATASET_NAME == "feelingblue":
        from src.evaluate_feelingblue import evaluate as evaluate_feelingblue

        return evaluate_feelingblue()
    if Config.DATASET_NAME != "artemis":
        raise ValueError(f"Unsupported dataset: {Config.DATASET_NAME}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    non_blocking = bool(getattr(Config, "NON_BLOCKING", True))

    split_seed = getattr(Config, "SPLIT_SEED", 42)
    val_split = getattr(Config, "VAL_SPLIT", 0.2)

    print("Loading validation split...")
    full_dataset = ArtDataset(split="all", val_ratio=val_split, split_seed=split_seed)
    split_plan = compute_zero_shot_emotion_split(full_dataset.data)
    holdout_emotions = set(split_plan["holdout_emotions"])
    holdout_image_keys = {
        image_key
        for image_key, emotions in full_dataset.image_to_emotions.items()
        if set(emotions).intersection(holdout_emotions)
    }
    dataset = ArtDataset(
        split="val",
        val_ratio=val_split,
        split_seed=split_seed,
        allowed_emotions=split_plan["seen_emotions"],
        excluded_image_keys=holdout_image_keys,
    )
    candidate_emotions = dataset.emotions
    print(f"Validation pairs: {len(dataset)} | Unique images: {len(dataset.image_to_emotions)}")

    if len(dataset) == 0:
        raise RuntimeError("Validation split is empty. Increase dataset size or reduce VAL_SPLIT.")

    loader = _make_loader(dataset, batch_size=getattr(Config, "EVAL_BATCH_SIZE", Config.BATCH_SIZE))

    expected_signature = compute_zero_shot_split_signature(split_plan)
    checkpoint_path, checkpoint = _select_checkpoint(expected_signature)
    print(f"Loading checkpoint: {checkpoint_path} (epoch {checkpoint.get('epoch', '?')})")
    model = CLIPFineTuner().to(device)
    state = checkpoint["model_state_dict"]
    model.load_checkpoint_state_dict(state)

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    configured_gpu_ids = getattr(Config, "GPU_IDS", None)
    active_gpu_ids = (
        list(range(gpu_count))
        if configured_gpu_ids is None
        else [int(device_id) for device_id in configured_gpu_ids]
    )
    if (
        device == "cuda"
        and getattr(Config, "MULTI_GPU", True)
        and len(active_gpu_ids) > 1
    ):
        model.enable_data_parallel()
        print(f"Evaluation using DataParallel on GPUs {active_gpu_ids}")

    model.eval()

    print("Scoring positive and negative validation pairs...")
    pos_scores = []
    neg_scores = []
    skipped_batches = 0
    rng = random.Random(getattr(Config, "NEGATIVE_SEED", 123) + 99)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval"):
            if batch is None:
                skipped_batches += 1
                continue

            emotions = batch.pop("raw_emotions", None)
            image_keys = batch.pop("image_keys", None)
            batch.pop("raw_texts", None)

            if not emotions or not image_keys:
                skipped_batches += 1
                continue

            batch = _move_to_device(batch, device=device, non_blocking=non_blocking)

            neg_texts = []
            valid_indices = []
            for index, (image_key, _) in enumerate(zip(image_keys, emotions)):
                neg_emotion = dataset.sample_negative_emotion(
                    image_key=image_key,
                    rng=rng,
                )
                if neg_emotion is None:
                    continue
                valid_indices.append(index)
                neg_texts.append(format_emotion_prompt(neg_emotion))

            if not neg_texts:
                skipped_batches += 1
                continue

            # Keep only rows for which a true negative exists. The dataset may
            # contain images whose entire candidate set is positively labelled.
            if len(valid_indices) != len(image_keys):
                batch = {
                    key: value[valid_indices]
                    for key, value in batch.items()
                }

            neg_inputs = processor(
                text=neg_texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=Config.TEXT_MAX_LENGTH,
            )
            neg_inputs = {k: v.to(device, non_blocking=non_blocking) for k, v in neg_inputs.items()}

            pos_logits = model.pair_logits(
                pixel_values=batch["pixel_values"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                temperature=Config.TEMPERATURE,
            )

            neg_logits = model.pair_logits(
                pixel_values=batch["pixel_values"],
                input_ids=neg_inputs["input_ids"],
                attention_mask=neg_inputs["attention_mask"],
                temperature=Config.TEMPERATURE,
            )

            pos_scores.append(torch.sigmoid(pos_logits).cpu())
            neg_scores.append(torch.sigmoid(neg_logits).cpu())

    if not pos_scores:
        raise RuntimeError(
            "No valid evaluation scores extracted. "
            "All batches were skipped, likely due to invalid image paths in pairs.json. "
            "Run preprocess.py once in the current environment and retry."
        )

    pos_scores = torch.cat(pos_scores, dim=0)
    neg_scores = torch.cat(neg_scores, dim=0)

    scores = torch.cat([pos_scores, neg_scores], dim=0)
    labels = torch.cat(
        [
            torch.ones_like(pos_scores, dtype=torch.long),
            torch.zeros_like(neg_scores, dtype=torch.long),
        ],
        dim=0,
    )

    threshold, calibrated_f1 = _best_threshold(scores, labels)
    metrics = _binary_metrics(scores=scores, labels=labels, threshold=threshold)
    auc = _auroc(scores=scores, labels=labels)

    ranking = _ranking_metrics(
        model=model,
        dataset=dataset,
        candidate_emotions=candidate_emotions,
        device=device,
    )
    rejection = _rejection_calibration(
        model=model,
        dataset=dataset,
        candidate_emotions=candidate_emotions,
        device=device,
    )
    calibration_path = Path(Config.REJECTION_CALIBRATION_FILE)
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_path.write_text(json.dumps(rejection, indent=2), encoding="utf-8")
    print(f"Rejection calibration saved to: {calibration_path}")

    print(f"\nEvaluation Summary: Skipped batches={skipped_batches}")
    print("Pair Matching Metrics (Validation)")
    print(f"  Pos pairs: {len(pos_scores)} | Neg pairs: {len(neg_scores)}")
    print(f"  Calibrated threshold: {threshold:.6f}")
    print(f"  Accuracy@threshold: {metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision@threshold: {metrics['precision'] * 100:.2f}%")
    print(f"  Recall@threshold: {metrics['recall'] * 100:.2f}%")
    print(f"  F1@threshold: {calibrated_f1 * 100:.2f}%")
    print(f"  AUROC: {auc * 100:.2f}%")
    print("Ranking Metrics (Validation Images)")
    print(f"  Images evaluated: {ranking['images']}")
    print(f"  Hit@1: {ranking['hit_at_1'] * 100:.2f}%")
    print(f"  Hit@3: {ranking['hit_at_3'] * 100:.2f}%")
    print(f"  MRR: {ranking['mrr']:.4f}")

    results_path = Path(getattr(Config, "EVALUATION_RESULTS_FILE"))
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "checkpoint": str(checkpoint_path),
        "skipped_batches": skipped_batches,
        "pair_matching": {
            **metrics,
            "auroc": auc,
            "positive_pairs": len(pos_scores),
            "negative_pairs": len(neg_scores),
            "threshold": threshold,
            "threshold_selection_metric": "f1",
        },
        "ranking": ranking,
        "rejection_calibration": rejection,
    }
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Evaluation results saved to: {results_path}")


if __name__ == "__main__":
    evaluate()