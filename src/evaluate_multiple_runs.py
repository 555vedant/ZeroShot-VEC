import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import Config


METRICS = {
    "validation": {
        "pair_matching": ("accuracy", "precision", "recall", "f1", "auroc"),
        "ranking": ("hit_at_1", "hit_at_3", "mrr"),
    },
    "zero_shot": {
        "pair_matching": ("accuracy", "precision", "recall", "f1", "auroc"),
        "ranking": ("hit_at_1", "hit_at_3", "mrr"),
    },
}


def _parse_seeds(value):
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Seeds must be comma-separated integers.") from exc

    if len(seeds) < 2:
        raise argparse.ArgumentTypeError("Provide at least two distinct seeds.")
    if len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("Seeds must be unique.")
    return seeds


def _read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _aggregate(runs):
    aggregate = {}
    for evaluation_name, sections in METRICS.items():
        aggregate[evaluation_name] = {}
        for section_name, metric_names in sections.items():
            aggregate[evaluation_name][section_name] = {}
            for metric_name in metric_names:
                values = [
                    float(run[evaluation_name][section_name][metric_name])
                    for run in runs
                ]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError(
                        f"Non-finite {evaluation_name}.{section_name}.{metric_name} "
                        "found in run results."
                    )
                aggregate[evaluation_name][section_name][metric_name] = {
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values),
                }
    return aggregate


def _aggregate_feelingblue(runs):
    metric_names = (
        "macro_spearman",
        "macro_pairwise_accuracy",
        "pairwise_accuracy",
    )
    aggregate = {"validation": {"relative_ranking": {}}}
    for metric_name in metric_names:
        values = [
            run["validation"]["relative_ranking"][metric_name]
            for run in runs
        ]
        if any(value is None or not math.isfinite(float(value)) for value in values):
            raise ValueError(
                f"Non-finite validation.relative_ranking.{metric_name} found."
            )
        aggregate["validation"]["relative_ranking"][metric_name] = {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values),
        }
    return aggregate


def _write_csv(path, runs, aggregate):
    metric_columns = [
        f"{evaluation}.{section}.{metric}"
        for evaluation, sections in METRICS.items()
        for section, metrics in sections.items()
        for metric in metrics
    ]
    columns = ["row_type", "seed"] + metric_columns

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for run in runs:
            row = {"row_type": "run", "seed": run["seed"]}
            for evaluation, sections in METRICS.items():
                for section, metrics in sections.items():
                    for metric in metrics:
                        key = f"{evaluation}.{section}.{metric}"
                        row[key] = run[evaluation][section][metric]
            writer.writerow(row)

        for statistic in ("mean", "std"):
            row = {"row_type": statistic, "seed": ""}
            for evaluation, sections in METRICS.items():
                for section, metrics in sections.items():
                    for metric in metrics:
                        key = f"{evaluation}.{section}.{metric}"
                        row[key] = aggregate[evaluation][section][metric][statistic]
            writer.writerow(row)


def _write_feelingblue_csv(path, runs, aggregate):
    metric_names = (
        "macro_spearman",
        "macro_pairwise_accuracy",
        "pairwise_accuracy",
    )
    fields = ["row_type", "seed"] + list(metric_names)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            row = {
                "row_type": "run",
                "seed": run["seed"],
                **run["validation"]["relative_ranking"],
            }
            writer.writerow({key: row.get(key, "") for key in fields})
        for statistic in ("mean", "std"):
            row = {"row_type": statistic, "seed": ""}
            row.update(
                {
                    name: aggregate["validation"]["relative_ranking"][name][statistic]
                    for name in metric_names
                }
            )
            writer.writerow(row)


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
        default=_parse_seeds("42,43,44,45,46"),
        help="Comma-separated training seeds (default: 42,43,44,45,46).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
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
        "--output-dir",
        type=Path,
        default=(
            Config.WORK_DIR / f"{Config.DATASET_NAME}_multi_run_results"
            if Config.IS_KAGGLE
            else PROJECT_ROOT
            / "data"
            / (
                "feelingblue_multi_run_results"
                if Config.DATASET_NAME == "feelingblue"
                else "multi_run_results"
            )
        ),
        help="New or empty directory for per-run checkpoints and summaries.",
    )
    args = parser.parse_args()
    if args.class_weight_power < 0:
        parser.error("--class-weight-power must be non-negative.")

    output_dir = args.output_dir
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

    run_results = []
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

        print(f"\n===== Training and evaluating seed {seed} =====", flush=True)
        _run_command(PROJECT_ROOT / "src" / "train.py", run_env)
        _run_command(PROJECT_ROOT / "src" / "evaluate.py", run_env)

        results_dir = run_dir / "results"
        run_result = {
            "seed": seed,
            "validation": _read_json(results_dir / "evaluation_results.json"),
        }
        if is_feelingblue:
            run_results.append(run_result)
        else:
            _run_command(PROJECT_ROOT / "src" / "zero-short-evaluation.py", run_env)
            run_result["zero_shot"] = _read_json(
                results_dir / "zero_shot_evaluation_results.json"
            )
            run_results.append(run_result)

    aggregate = (
        _aggregate_feelingblue(run_results)
        if is_feelingblue
        else _aggregate(run_results)
    )
    summary = {
        "dataset": Config.DATASET_NAME,
        "seeds": args.seeds,
        "split_seed": args.split_seed,
        "class_weight_power": args.class_weight_power,
        "class_weight_max": Config.CLASS_WEIGHT_MAX,
        "dataset_manifest": str(source_data_file),
        "runs": run_results,
        "aggregate": aggregate,
    }
    summary_path = output_dir / "aggregate_results.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if is_feelingblue:
        _write_feelingblue_csv(
            output_dir / "aggregate_metrics.csv", run_results, aggregate
        )
    else:
        _write_csv(output_dir / "aggregate_metrics.csv", run_results, aggregate)
    print(f"\nAggregate JSON: {summary_path}")
    print(f"Aggregate CSV:  {output_dir / 'aggregate_metrics.csv'}")


if __name__ == "__main__":
    main()
