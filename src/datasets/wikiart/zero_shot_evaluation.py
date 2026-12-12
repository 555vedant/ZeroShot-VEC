import torch
from tqdm import tqdm
import random
import json
from collections import defaultdict
from pathlib import Path

from src.datasets.common import (
    format_emotion_prompt,
    get_processor,
)
from src.datasets.wikiart.dataset import (
    ArtDataset,
    compute_zero_shot_emotion_split,
    compute_zero_shot_split_signature,
)
from src.model import CLIPFineTuner
from src.evaluation_utils import (
    binary_auroc as _auroc,
    binary_metrics as _binary_metrics,
    make_data_loader as _make_loader,
    move_to_device as _move_to_device,
    ranking_metrics as _ranking_metrics,
    select_checkpoint as _select_checkpoint,
)
from utils.helpers import resolve_project_path as _to_abs
from utils.config import Config


def _load_calibration_threshold():
    path = _to_abs(getattr(Config, "EVALUATION_RESULTS_FILE", ""))
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(
            "Seen-validation calibration is missing or invalid. Run "
            "src/evaluate.py before zero-shot evaluation so the threshold is "
            "calibrated instead of defaulting to 0.5."
        ) from error

    threshold = results.get("pair_matching", {}).get("threshold")
    if not isinstance(threshold, (int, float)):
        raise RuntimeError(
            "Seen-validation calibration has no pair-matching threshold. "
            "Run src/evaluate.py before zero-shot evaluation."
        )
    return float(threshold)


def _build_zero_shot_eval_dataset(split_seed, val_split):
    all_dataset = ArtDataset(split="all", val_ratio=val_split, split_seed=split_seed)
    split_plan = compute_zero_shot_emotion_split(all_dataset.data)
    holdout_emotions = split_plan["holdout_emotions"]
    source = split_plan["source"]
    holdout_set = set(holdout_emotions)

    filtered_records = [record for record in all_dataset.data if record.get("emotion") in holdout_set]

    if not filtered_records:
        raise RuntimeError(
            "Zero-shot holdout emotions were resolved, but no records matched them in pairs.json."
        )

    image_to_emotions = defaultdict(set)
    for record in filtered_records:
        emotion = record.get("emotion")
        image_key = record.get("image_key", record.get("image"))
        if emotion and image_key:
            image_to_emotions[image_key].add(emotion)

    all_dataset.data = filtered_records
    all_dataset.image_to_emotions = dict(image_to_emotions)
    all_dataset.emotions = holdout_emotions
    all_dataset.valid_count = len(filtered_records)

    holdout_image_keys = set(image_to_emotions)
    if not holdout_image_keys:
        raise RuntimeError("Zero-shot evaluation has no valid holdout image IDs.")

    return {
        "dataset": all_dataset,
        "split_plan": split_plan,
        "candidate_emotions": holdout_emotions,
        "train_emotions": split_plan["seen_emotions"],
        "all_emotions": split_plan["all_emotions"],
        "holdout_source": source,
        "holdout_image_keys": holdout_image_keys,
    }


def evaluate():
    if Config.DATASET_NAME != "artemis":
        raise ValueError(
            "Strict zero-shot emotion evaluation is only defined for the "
            "ArtEmis pair dataset. FeelingBlue uses relative-score ranking; "
            "run src/evaluate.py for its validation metrics."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = get_processor()
    print(f"Using device: {device}")
    non_blocking = bool(getattr(Config, "NON_BLOCKING", True))

    split_seed = getattr(Config, "SPLIT_SEED", 42)
    val_split = getattr(Config, "VAL_SPLIT", 0.2)

    print("Building strict zero-shot evaluation split...")
    zero_shot = _build_zero_shot_eval_dataset(split_seed=split_seed, val_split=val_split)
    dataset = zero_shot["dataset"]
    candidate_emotions = zero_shot["candidate_emotions"]
    train_emotions = set(zero_shot["train_emotions"])
    all_emotions = set(zero_shot["all_emotions"])
    unseen_emotions = sorted(set(candidate_emotions))

    print(
        f"Zero-shot pairs: {len(dataset)} | Unique images: {len(dataset.image_to_emotions)} "
        f"| Candidate unseen emotions: {len(candidate_emotions)}"
    )
    print(
        f"Emotion coverage: train_seen={len(train_emotions)} | all={len(all_emotions)} "
        f"| unseen_eval={len(unseen_emotions)}"
    )
    print(f"Holdout source: {zero_shot['holdout_source']}")
    print(f"Unseen emotions: {unseen_emotions}")

    if len(dataset) == 0:
        raise RuntimeError("Zero-shot evaluation split is empty.")

    loader = _make_loader(dataset, batch_size=getattr(Config, "EVAL_BATCH_SIZE", Config.BATCH_SIZE))

    expected_signature = compute_zero_shot_split_signature(zero_shot["split_plan"])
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

    print("Scoring positive and negative zero-shot pairs...")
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

    threshold = _load_calibration_threshold()
    metrics = _binary_metrics(scores=scores, labels=labels, threshold=threshold)
    auc = _auroc(scores=scores, labels=labels)

    ranking = _ranking_metrics(
        model=model,
        dataset=dataset,
        candidate_emotions=candidate_emotions,
        device=device,
    )

    print(f"\nEvaluation Summary: Skipped batches={skipped_batches}")
    print("Pair Matching Metrics (Zero-Shot)")
    print(f"  Pos pairs: {len(pos_scores)} | Neg pairs: {len(neg_scores)}")
    print(f"  Calibration threshold (seen validation): {threshold:.6f}")
    print(f"  Accuracy@threshold: {metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision@threshold: {metrics['precision'] * 100:.2f}%")
    print(f"  Recall@threshold: {metrics['recall'] * 100:.2f}%")
    print(f"  F1@threshold: {metrics['f1'] * 100:.2f}%")
    print(f"  AUROC: {auc * 100:.2f}%")
    print("Ranking Metrics (Zero-Shot Images)")
    print(f"  Images evaluated: {ranking['images']}")
    print(f"  Hit@1: {ranking['hit_at_1'] * 100:.2f}%")
    print(f"  Hit@3: {ranking['hit_at_3'] * 100:.2f}%")
    print(f"  MRR: {ranking['mrr']:.4f}")

    results_path = Path(Config.OUTPUT_RESULTS_DIR) / "zero_shot_evaluation_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "split_seed": split_seed,
        "split_signature": expected_signature,
        "holdout_emotions": unseen_emotions,
        "skipped_batches": skipped_batches,
        "pair_matching": {
            **metrics,
            "auroc": auc,
            "positive_pairs": len(pos_scores),
            "negative_pairs": len(neg_scores),
            "threshold": threshold,
        },
        "ranking": ranking,
    }
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Zero-shot evaluation results saved to: {results_path}")


if __name__ == "__main__":
    evaluate()