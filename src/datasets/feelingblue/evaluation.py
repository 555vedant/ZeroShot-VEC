import json
from pathlib import Path

import torch
from tqdm import tqdm

from src.datasets.common import get_processor
from src.evaluation_utils import (
    make_data_loader,
    move_to_device,
    select_checkpoint,
)
from src.datasets.feelingblue.dataset import (
    FeelingBlueDataset,
    relative_ranking_metrics,
)
from src.model import CLIPFineTuner
from utils.config import Config


def evaluate():
    if Config.DATASET_NAME != "feelingblue":
        raise ValueError(
            "This evaluator is for FeelingBlue; select it with "
            "Config.DATASET_NAME = 'feelingblue'."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = get_processor()
    split_seed = int(getattr(Config, "SPLIT_SEED", 42))
    val_ratio = float(getattr(Config, "VAL_SPLIT", 0.2))
    dataset = FeelingBlueDataset(
        split="val",
        val_ratio=val_ratio,
        split_seed=split_seed,
    )
    if not dataset:
        raise RuntimeError("FeelingBlue validation split is empty.")

    loader = make_data_loader(
        dataset,
        batch_size=getattr(Config, "EVAL_BATCH_SIZE", Config.BATCH_SIZE),
    )
    checkpoint_path, checkpoint = select_checkpoint(dataset.split_signature)
    print(f"Loading checkpoint: {checkpoint_path}")

    model = CLIPFineTuner().to(device)
    model.load_checkpoint_state_dict(checkpoint["model_state_dict"])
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
    model.eval()

    predictions = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="FeelingBlue validation"):
            if batch is None:
                continue
            emotions = batch.pop("raw_emotions")
            scores = batch.pop("raw_scores")
            batch.pop("raw_texts", None)
            batch.pop("image_keys", None)
            batch = move_to_device(
                batch,
                device=device,
                non_blocking=bool(getattr(Config, "NON_BLOCKING", True)),
            )
            logits = model.pair_logits(
                pixel_values=batch["pixel_values"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                temperature=Config.TEMPERATURE,
            )
            predictions.extend(
                (emotion, float(score), float(prediction))
                for emotion, score, prediction in zip(
                    emotions,
                    scores.tolist(),
                    logits.detach().float().cpu().tolist(),
                )
            )

    metrics = relative_ranking_metrics(predictions)
    results_path = Path(Config.EVALUATION_RESULTS_FILE)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "dataset": "feelingblue",
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "split_seed": split_seed,
        "split_signature": dataset.split_signature,
        "validation_records": len(predictions),
        "relative_ranking": metrics,
    }
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("FeelingBlue validation")
    print(f"  Records: {len(predictions)}")
    print(f"  Macro Spearman: {metrics['macro_spearman']}")
    print(f"  Macro pairwise accuracy: {metrics['macro_pairwise_accuracy']:.4f}")
    print(f"  Results saved to: {results_path}")
    return results


if __name__ == "__main__":
    evaluate()
