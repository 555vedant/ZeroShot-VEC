import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import Config


METRICS = {
    "artemis": (
        ("validation", "pair_matching", "accuracy"),
        ("validation", "pair_matching", "precision"),
        ("validation", "pair_matching", "recall"),
        ("validation", "pair_matching", "f1"),
        ("validation", "pair_matching", "auroc"),
        ("validation", "ranking", "hit_at_1"),
        ("validation", "ranking", "hit_at_3"),
        ("validation", "ranking", "mrr"),
        ("zero_shot", "pair_matching", "accuracy"),
        ("zero_shot", "pair_matching", "precision"),
        ("zero_shot", "pair_matching", "recall"),
        ("zero_shot", "pair_matching", "f1"),
        ("zero_shot", "pair_matching", "auroc"),
        ("zero_shot", "ranking", "hit_at_1"),
        ("zero_shot", "ranking", "hit_at_3"),
        ("zero_shot", "ranking", "mrr"),
    ),
    "feelingblue": (
        ("validation", "relative_ranking", "macro_spearman"),
        ("validation", "relative_ranking", "macro_pairwise_accuracy"),
        ("validation", "relative_ranking", "pairwise_accuracy"),
    ),
}


def _parse_seeds(value):
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Seeds must be comma-separated integers.") from exc

    if not seeds:
        raise argparse.ArgumentTypeError("Provide at least one seed.")
    if len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("Seeds must be unique.")
    return seeds


def _read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _value_at_path(record, path):
    for key in path:
        record = record[key]
    return record


def _set_at_path(record, path, value):
    for key in path[:-1]:
        record = record.setdefault(key, {})
    record[path[-1]] = value


def _aggregate(runs, metric_paths):
    aggregate = {}
    for path in metric_paths:
        raw_values = [_value_at_path(run, path) for run in runs]
        if any(
            value is None or not math.isfinite(float(value))
            for value in raw_values
        ):
            raise ValueError(
                f"Non-finite {'.'.join(path)} found in run results."
            )
        values = [float(value) for value in raw_values]
        _set_at_path(
            aggregate,
            path,
            {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else None,
            },
        )
    return aggregate


def _format_metric(value, metric_name):
    if value is None:
        return "n/a"
    value = float(value)
    if metric_name in {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
        "hit_at_1",
        "hit_at_3",
        "pairwise_accuracy",
        "macro_pairwise_accuracy",
    }:
        return f"{value * 100:.2f}%"
    return f"{value:.4f}"


def _print_final_metrics(runs, aggregate, metric_paths):
    sections = {}
    for metric_path in metric_paths:
        sections.setdefault(metric_path[0], []).append(metric_path)

    seed_labels = [f"seed {run['seed']}" for run in runs]
    metric_width = max(
        len("Metric"),
        *(len(" / ".join(part.replace("_", " ").title() for part in path[1:]))
          for path in metric_paths),
    )
    seed_width = max(10, *(len(label) for label in seed_labels))
    summary_width = 23

    print(f"\nFinal evaluation metrics across {len(runs)} seed(s)")
    for section, paths in sections.items():
        print(f"\n{section.replace('_', ' ').title()}")
        headings = ["Metric"] + seed_labels + ["Mean ± Std"]
        widths = [metric_width] + [seed_width] * len(seed_labels) + [summary_width]
        print(" | ".join(label.ljust(width) for label, width in zip(headings, widths)))
        print("-+-".join("-" * width for width in widths))

        for path in paths:
            metric_label = " / ".join(
                part.replace("_", " ").title() for part in path[1:]
            )
            metric_name = path[-1]
            run_values = [
                _format_metric(_value_at_path(run, path), metric_name)
                for run in runs
            ]
            stats = _value_at_path(aggregate, path)
            mean = _format_metric(stats["mean"], metric_name)
            std = _format_metric(stats["std"], metric_name)
            summary = mean if stats["std"] is None else f"{mean} ± {std}"
            cells = [metric_label] + run_values + [summary]
            print(" | ".join(value.ljust(width) for value, width in zip(cells, widths)))


def _run_command(script_path, env):
    subprocess.run(
        [sys.executable, "-u", str(script_path)],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate independent seeded runs, then report mean and "
            "sample standard deviation."
        )
    )
    parser.add_argument(
        "--seeds",
        type=_parse_seeds,
        default=Config.TRAINING_SEEDS,
        help=(
            "Comma-separated training seeds; defaults to Config.TRAINING_SEEDS "
            "(42,43,44,45,46 by default)."
        ),
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=Config.SPLIT_SEED,
        help="Fixed dataset split seed shared by every run (default: 42).",
    )
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=Config.CLASS_WEIGHT_POWER,
        help=(
            "How strongly to oversample less frequent emotions; use 0 for "
            "ordinary shuffled sampling."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=Config.EPOCHS,
        help=f"Total epochs per seed (default: {Config.EPOCHS}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Run directory (must be new or empty; defaults to a timestamped folder).",
    )
    args = parser.parse_args()
    if args.class_weight_power < 0:
        parser.error("--class-weight-power must be non-negative.")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")

    output_dir = args.output_dir
    if output_dir is None:
        output_root = (
            Config.WORK_DIR / f"{Config.DATASET_NAME}_multi_run_results"
            if Config.IS_KAGGLE
            else PROJECT_ROOT
            / "data"
            / (
                "feelingblue_multi_run_results"
                if Config.DATASET_NAME == "feelingblue"
                else "multi_run_results"
            )
        )
        output_dir = output_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    if not output_dir.is_absolute():
        output_dir = (PROJECT_ROOT / output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Choose a new directory "
            "to avoid overwriting previous runs."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    is_feelingblue = Config.DATASET_NAME == "feelingblue"
    source_data_file = Path(
        Config.FEELINGBLUE_SCORE_FILE if is_feelingblue else Config.DATA_FILE
    ).resolve()
    if not source_data_file.is_file():
        raise FileNotFoundError(f"Dataset input file not found: {source_data_file}")

    runs = []
    for seed in args.seeds:
        run_dir = output_dir / f"seed_{seed}"
        run_env = os.environ.copy()
        run_env.update(
            {
                "RUN_SEED": str(seed),
                "SPLIT_SEED": str(args.split_seed),
                "ZERO_SHOT_SPLIT_SEED": str(args.split_seed),
                "NEGATIVE_SEED": str(seed + 10000),
                "CLASS_WEIGHT_POWER": str(args.class_weight_power),
                "TRAIN_EPOCHS": str(args.epochs),
                "RESUME_ADDITIONAL_EPOCHS": "0",
                "CLIP_DATASET_NAME": Config.DATASET_NAME,
                "CLIP_RUN_OUTPUT_DIR": str(run_dir),
                "CLIP_CHECKPOINT_PATH": str(run_dir / "models" / "best_model.pt"),
            }
        )
        if is_feelingblue:
            run_env["FEELINGBLUE_SCORE_FILE"] = str(source_data_file)
            run_env["FEELINGBLUE_IMAGE_DIR"] = str(Config.FEELINGBLUE_IMAGE_DIR)
        else:
            run_env["CLIP_DATA_FILE"] = str(source_data_file)

        print(f"\n===== Training seed {seed} =====", flush=True)
        _run_command(PROJECT_ROOT / "src" / "train.py", run_env)

        runs.append((seed, run_dir, run_env))

    run_results = []
    for seed, run_dir, run_env in runs:
        print(f"\n===== Evaluating seed {seed} =====", flush=True)
        _run_command(PROJECT_ROOT / "src" / "evaluate.py", run_env)

        results_dir = run_dir / "results"
        run_result = {
            "seed": seed,
            "validation": _read_json(results_dir / "evaluation_results.json"),
        }
        if not is_feelingblue:
            _run_command(
                PROJECT_ROOT / "src" / "zero-short-evaluation.py",
                run_env,
            )
            run_result["zero_shot"] = _read_json(
                results_dir / "zero_shot_evaluation_results.json"
            )
        run_results.append(run_result)

    metric_paths = METRICS[Config.DATASET_NAME]
    aggregate = _aggregate(run_results, metric_paths)
    _print_final_metrics(run_results, aggregate, metric_paths)


if __name__ == "__main__":
    main()
