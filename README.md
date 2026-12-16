# Visual–Emotion Coherence Modeling

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c)
![Model](https://img.shields.io/badge/model-CLIP%20ViT--B%2F32-informational)
![Task](https://img.shields.io/badge/task-zero--shot%20emotion%20matching-success)

An open-vocabulary system that measures how well a painting aligns with a given emotion and returns a **coherence score between 0 and 1**. Paintings and emotion descriptions are mapped into a shared CLIP embedding space, so any image–emotion pair can be scored, including emotions never seen during training, without retraining.

---

## Table of Contents

1. [Highlights](#highlights)
2. [Results](#results)
3. [How It Works](#how-it-works)
4. [Tech Stack](#tech-stack)
5. [Repository Layout](#repository-layout)
6. [Getting Started](#getting-started)
7. [Data](#data)
8. [Training](#training)
9. [Evaluation Protocol](#evaluation-protocol)
10. [Configuration Reference](#configuration-reference)
11. [Visualizing Results](#visualizing-results)
12. [Outputs](#outputs)
13. [Citation](#citation)
14. [Contact](#contact)

---

## Highlights

- **Open vocabulary.** Scores free-form emotion descriptions rather than a fixed label set, with no classifier head.
- **Targeted adaptation.** Trains only the final six visual transformer blocks and the visual projection; the text encoder stays frozen so the pretrained text space is preserved.
- **Multi-label aware.** A symmetric multi-positive contrastive loss treats every annotated emotion of an image as a positive, instead of a false negative.
- **Leakage-controlled evaluation.** Image-disjoint validation and strict label-held-out zero-shot splits; any image with a held-out emotion is removed from training.
- **Reproducible.** Multi-seed runner (seeds 42–46) with a fixed data split and per-seed run directories.
- **Two data pipelines.** WikiArt + ArtEmis and EmoArt share one training and evaluation implementation.

---

## Results

Five-seed means (seeds 42–46) under a fixed split. Metrics are percentages except MRR. Thresholds are calibrated on seen validation data and reused for zero-shot evaluation.

| Metric        | WikiArt–ArtEmis (Validation) | WikiArt–ArtEmis (Zero-shot) | EmoArt (Validation) | EmoArt (Zero-shot) |
|---------------|:----------------------------:|:---------------------------:|:-------------------:|:------------------:|
| Emotion candidates | 7 | 2 | 10 | 2 |
| Accuracy      | 71.18  | 61.05  | 71.76 | 65.20  |
| Precision     | 65.55  | 58.87  | 65.93 | 62.08  |
| Recall        | 80.87  | 76.64  | 85.93 | 85.88  |
| F1            | 72.41  | 64.63  | 75.97 | 70.70  |
| AUROC         | 76.16  | 61.32  | 79.41 | 67.58  |
| Hit@1         | 67.73  | 63.76  | 69.31 | 76.55  |
| Hit@3         | 95.78  | 100.00 | 88.47 | 100.00 |
| MRR           | 0.8121 | 0.8188 | 0.7922 | 0.8828 |

**Held-out emotions.** WikiArt–ArtEmis holds out *contentment* and *fear* (7 seen of 9 labels). EmoArt holds out *contentment* and *frustrated* (10 seen of 12 labels).

**Reading the table.**
- Zero-shot AUROC exceeds 50% on both pipelines, indicating above-chance discrimination on emotions never seen in training.
- Each zero-shot set has two candidates, so Hit@3 is 100% by construction. Hit@1 and MRR are the informative ranking metrics there.
- The two pipelines differ in annotation process and coverage, so the columns are complementary results, not a controlled dataset comparison.

---

## How It Works

The system is a dual-encoder built on a pretrained CLIP ViT-B/32.

1. The **image encoder** converts a painting into a feature vector.
2. The **text encoder** converts an emotion prompt into a feature vector.
3. Both vectors are projected into the shared embedding space and L2-normalized.
4. **Cosine similarity** is computed between the two vectors.
5. For pair matching, the similarity is mapped to a **coherence score in [0, 1]** with a temperature-scaled sigmoid (T = 0.07).

Higher scores indicate stronger alignment between the painting and the emotion.

**Prompt ensemble.** Emotions are encoded with an art-specific ensemble of templates (for example, "a painting that evokes *[emotion]*") plus contextual descriptions, rather than the bare emotion name. Each emotion's prompts are averaged and normalized. This follows the prompt-sensitivity findings of Widhoelzl and Takmaz, *Decoding Emotions in Abstract Art* ([arXiv:2405.06319](https://arxiv.org/abs/2405.06319)).

---

## Tech Stack

| Component             | Tool                                         |
|-----------------------|----------------------------------------------|
| Vision + Text Encoder | CLIP `ViT-B/32`                              |
| Framework             | PyTorch                                      |
| Language              | Python 3.10+                                 |
| Datasets              | WikiArt, ArtEmis, EmoArt                     |

---

## Repository Layout

Key entry points:

```
.
├── src/
│   ├── train.py                      # Single-run training
│   ├── evaluate_multiple_runs.py     # Multi-seed training + evaluation
│   ├── plot_evaluation_results.py    # Paper-ready figures
│   └── datasets/
│       └── wikiart/                  # Dataset-specific loaders and evaluators
├── utils/
│   └── config.py                     # Central configuration (e.g. TRAINING_SEEDS)
└── data/
    ├── wikiart/                      # Painting images
    ├── artemis/                      # Emotion annotations
    └── emoart/                       # EmoArt annotations and extracted images (optional)
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- A CUDA-capable GPU is recommended; training uses every visible CUDA GPU automatically via `DataParallel`.

### Installation

```bash
git clone <repository-url>
cd <repository-directory>
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Quick Start

Train and evaluate with the default five seeds and a fixed data split:

```bash
python src/evaluate_multiple_runs.py --epochs 5
```

---

## Data

| Dataset     | Role                                                                 |
|-------------|----------------------------------------------------------------------|
| **WikiArt** | Painting images across styles and artists                            |
| **ArtEmis** | Human-annotated emotional responses to paintings                     |
| **EmoArt**  | Paintings with dominant-emotion, visual, and affective annotations   |

Together they provide the image–emotion pairs used for training. The WikiArt–ArtEmis pipeline selects up to two top emotions per painting from ArtEmis histograms (retaining ties at the boundary). EmoArt contributes its annotated `dominant_emotion` label.

### Selecting a Dataset

Set `CLIP_DATASET_NAME` **before importing project modules**:

```python
import os
os.environ["CLIP_DATASET_NAME"] = "emoart"   # or "artemis" (default pipeline)
```

### EmoArt Setup

EmoArt preprocessing reads `Annotation.json`, extracts `description.third_section.dominant_emotion` and `image_path`, resolves annotations against the extracted image tree, and writes a separate `emoart_pairs.json` manifest. Unmatched annotations are counted and reported. The source schema is documented in the [EmoArt dataset card](https://huggingface.co/datasets/printblue/EmoArt-130k).

On Kaggle, the supplied download script stores the dataset at `/kaggle/working/emoart` and extracts archives under `images/`. The code discovers `/kaggle/working/emoart/Annotation.json` and its sibling `images/` directory automatically. For a different location, set `EMOART_ROOT` before importing project modules. The generated pair manifest is written to the working directory, never into the dataset source.

> **Note:** existing manifests are not regenerated automatically. Delete a stale manifest to rebuild it.

---

## Training

### Method

The model starts from pretrained CLIP weights and adapts only the visual side:

| Component                              | State      |
|----------------------------------------|------------|
| Final six visual transformer blocks    | Trainable  |
| Visual projection layer                | Trainable  |
| Earlier visual blocks                  | Frozen     |
| Text encoder and text projection       | Frozen     |
| CLIP logit scale                       | Frozen     |

Freezing the text encoder keeps adapted image representations aligned with unseen emotion words, which is what enables zero-shot evaluation.

### Objective

- **Symmetric multi-positive contrastive loss.** The average of image-to-text and text-to-image losses over batches of image–emotion pairs. All annotated emotions of an image are positives.
- **Hardest-valid-negative margin.** An in-batch margin term (weight 0.1, margin 0.05) that emphasizes the highest-scoring valid non-positive. Annotated emotions are excluded from the negative set.

### Default Hyperparameters

| Setting                    | Value                                         |
|----------------------------|-----------------------------------------------|
| Optimizer                  | AdamW                                         |
| Epochs per seed            | 5                                             |
| Batch size                 | 64                                            |
| Base learning rate         | 1e-5 (visual backbone at 0.2× base)           |
| Weight decay               | 1e-3                                          |
| Schedule                   | Cosine                                        |
| Gradient clipping          | Max norm 1.0                                  |
| Mixed precision            | Enabled when CUDA is available                |
| Class-balanced sampling    | Power 0.5 (`--class-weight-power`)            |

### Multi-GPU and Input Pipeline

On Kaggle and other multi-GPU runtimes, training uses every visible CUDA GPU through `DataParallel` and decodes images in parallel workers. Tune the input pipeline without editing code:

```bash
TRAIN_NUM_WORKERS=8 TRAIN_PREFETCH_FACTOR=4 TRAIN_BATCH_SIZE=64 python src/train.py
```

Keep the batch size divisible by the number of visible GPUs so every GPU receives work on each step. Set `TRAIN_NUM_WORKERS=0` if the runtime does not support worker processes.

### Multi-Seed Runs

```bash
python src/evaluate_multiple_runs.py --epochs 5
```

- Trains all configured seeds first, then evaluates each seed on seen validation and strict zero-shot data.
- Default seeds are `(42, 43, 44, 45, 46)`. Change `TRAINING_SEEDS` in `utils/config.py` (or set the environment variable before importing project modules). Use `"42"` for a single run.
- `--epochs` is the **total** number of epochs per seed. Each seed starts in its own fresh run directory, so an older checkpoint can never silently add to or replace the requested epoch count.
- All seeds share one data split, so results reflect variation across training and negative sampling.
- The console prints per-seed metrics and a mean ± standard deviation summary. No aggregate CSV or JSON report is created. Checkpoints, training logs, and per-run evaluation artifacts are saved in each run directory.
- Runs are written to a timestamped folder under the dataset's `*_multi_run_results` directory. Use `--output-dir` to choose another new or empty directory.
- Use `--class-weight-power 0` for ordinary shuffled sampling.

---

## Evaluation Protocol

**Seen validation.** An image-disjoint split (20% validation by default) over seen emotions, shared by training and evaluation for both ArtEmis and EmoArt.

**Strict zero-shot.** Complete emotion labels are held out. Every image containing a held-out emotion is removed from training, including that image's records for other emotions. This prevents image-level leakage between seen-emotion training and unseen-emotion evaluation.

**Threshold calibration.** The pair-matching decision threshold is selected to maximize F1 on seen validation data and then reused, unchanged, for zero-shot evaluation. A fixed `0.5` cutoff is not meaningful for temperature-scaled CLIP logits.

**Metrics.**
- Binary pair matching: accuracy, precision, recall, F1, and AUROC (threshold-free).
- Ranking over candidate emotions: Hit@1, Hit@3, and MRR.

Binary evaluation pairs each positive record with a sampled non-positive emotion, producing balanced positive and negative counts.

---

## Configuration Reference

| Variable / Flag             | Where              | Purpose                                                   |
|-----------------------------|--------------------|-----------------------------------------------------------|
| `CLIP_DATASET_NAME`         | Environment        | Dataset pipeline: `artemis` or `emoart`                   |
| `EMOART_ROOT`               | Environment        | Custom EmoArt location                                    |
| `TRAINING_SEEDS`            | `utils/config.py`  | Seeds for multi-run training (default 42–46)              |
| `TRAIN_NUM_WORKERS`         | Environment        | Data-loading workers (`0` disables worker processes)      |
| `TRAIN_PREFETCH_FACTOR`     | Environment        | Batches prefetched per worker                             |
| `TRAIN_BATCH_SIZE`          | Environment        | Training batch size                                       |
| `--epochs`                  | CLI                | Total epochs per seed                                     |
| `--output-dir`              | CLI                | New or empty directory for run outputs                    |
| `--class-weight-power`      | CLI                | Class-balanced sampling power (`0` = ordinary shuffling)  |

Set environment variables before importing project modules.

---

## Visualizing Results

Generate paper-ready PNG and vector PDF figures from a completed multi-seed run:

```bash
python src/plot_evaluation_results.py
```

- Automatically selects the latest evaluated run and saves figures to its `figures/` subdirectory. Use `--run-dir /path/to/multi_run_folder` to choose a specific run.
- ArtEmis and EmoArt produce separate classification and ranking figures. Dots show individual seeds; diamonds and error bars show the mean and sample standard deviation.
- Every seed with a validation result file in the run folder is plotted, and the exact seed IDs included are printed. Use `--seeds 42,43` to restrict the plot; all explicitly requested seeds must have validation result files.
- If zero-shot result files are missing, available validation results are still plotted and the missing coverage is reported. Missing scores are never filled in or estimated.

---

## Outputs

| Output            | Description                                                    |
|-------------------|----------------------------------------------------------------|
| Coherence score   | Float in [0, 1] for any image–emotion pair                     |
| Ranked retrieval  | Top-k paintings sorted by emotional alignment                  |
| Zero-shot scoring | Works on emotion descriptions not seen during training         |

Scores quantify image–text alignment. They are not calibrated emotion intensities and do not measure human agreement.

---

## Citation

If you use this work, please cite:

```bibtex
@misc{kasar2026openvocab,
  title  = {Open-Vocabulary Visual--Emotion Matching in Paintings with Visual Adaptation of CLIP},
  author = {Kasar, Vedant},
  year   = {2026},
  note   = {Department of Computer Science and Engineering, IIIT Sri City}
}
```

Related work this project builds on: CLIP (Radford et al., 2021), ArtEmis (Achlioptas et al., 2021), EmoArt-130k, and Widhoelzl & Takmaz (2024).

---

## Contact

**Vedant Kasar**
Department of Computer Science and Engineering, IIIT Sri City
