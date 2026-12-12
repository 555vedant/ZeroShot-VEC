import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import Config


ARTEMIS_CLASSIFICATION_METRICS = (
    ("Accuracy", ("pair_matching", "accuracy")),
    ("Precision", ("pair_matching", "precision")),
    ("Recall", ("pair_matching", "recall")),
    ("F1 score", ("pair_matching", "f1")),
    ("AUROC", ("pair_matching", "auroc")),
)
ARTEMIS_RANKING_METRICS = (
    ("Hit@1", ("ranking", "hit_at_1")),
    ("Hit@3", ("ranking", "hit_at_3")),
    ("Mean reciprocal rank", ("ranking", "mrr")),
)
FEELINGBLUE_METRICS = (
    ("Macro Spearman", ("relative_ranking", "macro_spearman")),
    ("Macro pairwise accuracy", ("relative_ranking", "macro_pairwise_accuracy")),
    ("Pairwise accuracy", ("relative_ranking", "pairwise_accuracy")),
)

COLORS = {"validation": "#276FBF", "zero_shot": "#E07A2D"}


def _read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _result_paths(run_dir, dataset):
    for seed_dir in sorted(run_dir.glob("seed_*")):
        if not seed_dir.is_dir():
            continue
        try:
            seed = int(seed_dir.name.removeprefix("seed_"))
        except ValueError:
            continue

        results_dir = seed_dir / "results"
        validation_path = results_dir / "evaluation_results.json"
        zero_shot_path = results_dir / "zero_shot_evaluation_results.json"
        if not validation_path.is_file():
            continue
        if dataset == "artemis" and not zero_shot_path.is_file():
            print(f"Skipping incomplete seed {seed}: zero-shot results not found.")
            continue
        yield seed, validation_path, zero_shot_path


def _load_runs(run_dir, dataset):
    runs = []
    for seed, validation_path, zero_shot_path in _result_paths(run_dir, dataset):
        run = {"seed": seed, "validation": _read_json(validation_path)}
        if dataset == "artemis":
            run["zero_shot"] = _read_json(zero_shot_path)
        runs.append(run)
    if not runs:
        raise FileNotFoundError(
            f"No complete evaluation results found in {run_dir}. "
            "Run evaluate_multiple_runs.py first."
        )
    return runs


def _has_results(run_dir, dataset):
    return next(_result_paths(run_dir, dataset), None) is not None


def _default_run_root():
    if Config.IS_KAGGLE:
        return Config.WORK_DIR / f"{Config.DATASET_NAME}_multi_run_results"
    folder = (
        "feelingblue_multi_run_results"
        if Config.DATASET_NAME == "feelingblue"
        else "multi_run_results"
    )
    return PROJECT_ROOT / "data" / folder


def _find_latest_run(run_root, dataset):
    candidates = sorted(
        (path for path in run_root.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ) if run_root.is_dir() else []
    for candidate in candidates:
        if _has_results(candidate, dataset):
            return candidate
    raise FileNotFoundError(
        f"No evaluated multi-run folders found under {run_root}. "
        "Pass the correct folder with --run-dir."
    )


def _metric_value(record, path):
    for key in path:
        record = record[key]
    value = float(record)
    if not (-float("inf") < value < float("inf")):
        raise ValueError(f"Non-finite metric value at {'.'.join(path)}.")
    return value


def _plot_artemis_metrics(runs, metrics, output_dir, filename, title):
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    splits = ("validation", "zero_shot")
    group_offsets = {"validation": -0.16, "zero_shot": 0.16}

    for metric_index, (label, path) in enumerate(metrics):
        for split in splits:
            values = [_metric_value(run[split], path) * 100 for run in runs]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            jitter_width = min(0.055, 0.24 / max(len(values), 1))
            for run_index, value in enumerate(values):
                jitter = (run_index - (len(values) - 1) / 2) * jitter_width
                axis.scatter(
                    metric_index + group_offsets[split] + jitter,
                    value,
                    color=COLORS[split],
                    s=31,
                    alpha=0.7,
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=3,
                )
            axis.errorbar(
                metric_index + group_offsets[split],
                mean,
                yerr=std,
                fmt="D",
                color=COLORS[split],
                markersize=6,
                capsize=4,
                linewidth=1.5,
                zorder=4,
            )

    axis.set_xticks(range(len(metrics)))
    axis.set_xticklabels([label for label, _ in metrics])
    axis.set_ylim(0, 105)
    axis.set_ylabel("Score (%)")
    axis.set_title(title, loc="left", fontweight="bold", pad=12)
    axis.grid(axis="y", color="#D9DEE7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    legend = [
        Line2D([0], [0], marker="o", linestyle="", color=COLORS["validation"],
               label="Validation (seen emotions)"),
        Line2D([0], [0], marker="o", linestyle="", color=COLORS["zero_shot"],
               label="Zero-shot (held-out emotions)"),
        Line2D([0], [0], marker="D", linestyle="", color="#333333",
               label="Mean ± 1 SD; dots are individual seeds"),
    ]
    axis.legend(handles=legend, frameon=False, loc="lower right", fontsize=9)
    figure.text(
        0.01,
        0.01,
        f"Independent runs: n={len(runs)}. Error bars show sample standard deviation.",
        color="#596273",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    _save_figure(figure, output_dir, filename)
    plt.close(figure)


def _plot_feelingblue_metrics(runs, output_dir):
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for metric_index, (label, path) in enumerate(FEELINGBLUE_METRICS):
        values = [
            _metric_value(run["validation"], path)
            for run in runs
        ]
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        jitter_width = min(0.07, 0.28 / max(len(values), 1))
        for run_index, value in enumerate(values):
            jitter = (run_index - (len(values) - 1) / 2) * jitter_width
            axis.scatter(
                metric_index + jitter,
                value,
                color=COLORS["validation"],
                s=34,
                alpha=0.72,
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
            )
        axis.errorbar(
            metric_index,
            mean,
            yerr=std,
            fmt="D",
            color="#1F2937",
            markersize=6,
            capsize=4,
            linewidth=1.5,
            zorder=4,
        )

    axis.set_xticks(range(len(FEELINGBLUE_METRICS)))
    axis.set_xticklabels([label for label, _ in FEELINGBLUE_METRICS])
    values = [
        _metric_value(run["validation"], path)
        for run in runs
        for _, path in FEELINGBLUE_METRICS
    ]
    low, high = min(values), max(values)
    padding = max((high - low) * 0.2, 0.05)
    axis.set_ylim(low - padding, high + padding)
    axis.set_ylabel("Metric value (raw scale)")
    axis.set_title("FeelingBlue relative-ranking metrics", loc="left",
                   fontweight="bold", pad=12)
    axis.grid(axis="y", color="#D9DEE7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="", color=COLORS["validation"],
                   label="Individual seeds"),
            Line2D([0], [0], marker="D", linestyle="", color="#1F2937",
                   label="Mean ± 1 SD"),
        ],
        frameon=False,
        loc="best",
    )
    figure.text(
        0.01,
        0.01,
        f"Independent runs: n={len(runs)}. Error bars show sample standard deviation.",
        color="#596273",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    _save_figure(figure, output_dir, "feelingblue_metrics")
    plt.close(figure)


def _save_figure(figure, output_dir, filename):
    figure.savefig(output_dir / f"{filename}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_dir / f"{filename}.pdf", bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(
        description="Create paper-ready plots from multi-seed evaluation results."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="A multi-run folder containing seed_*/results; defaults to the latest evaluated run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Figure output folder (default: <run-dir>/figures).",
    )
    args = parser.parse_args()

    run_dir = args.run_dir or _find_latest_run(_default_run_root(), Config.DATASET_NAME)
    if not run_dir.is_dir():
        raise NotADirectoryError(f"Run directory does not exist: {run_dir}")
    runs = _load_runs(run_dir, Config.DATASET_NAME)
    output_dir = args.output_dir or run_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    if Config.DATASET_NAME == "artemis":
        _plot_artemis_metrics(
            runs,
            ARTEMIS_CLASSIFICATION_METRICS,
            output_dir,
            "artemis_classification_metrics",
            "ArtEmis pair-matching performance",
        )
        _plot_artemis_metrics(
            runs,
            ARTEMIS_RANKING_METRICS,
            output_dir,
            "artemis_ranking_metrics",
            "ArtEmis image-emotion ranking performance",
        )
    elif Config.DATASET_NAME == "feelingblue":
        _plot_feelingblue_metrics(runs, output_dir)
    else:
        raise ValueError(f"Unsupported dataset: {Config.DATASET_NAME}")

    print(f"Used {len(runs)} completed seed run(s) from: {run_dir}")
    print(f"Figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
