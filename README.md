# Visual–Emotion Coherence Modeling

A zero-shot multimodal system that measures how well a painting aligns with a given emotion — returning a coherence score between 0 and 1.

---

## Overview

Traditional emotion classification systems are limited to a fixed set of labels. This system takes a different approach — it maps paintings and emotion words into a shared embedding space, enabling it to score any image–emotion pair and generalize to emotions it has never seen before, without retraining.

---

## Tech Stack

| Component             | Tool                     |
|-----------------------|--------------------------|
| Vision + Text Encoder | OpenAI CLIP (`ViT-B/32`) |
| Framework             | PyTorch                  |
| Language              | Python 3.10+             |
| Datasets              | WikiArt, ArtEmis, FeelingBlue |

---

## Data

```
data/
├── wikiart/       # Painting images
└── artemis/       # Emotion annotations
```

- **WikiArt** — painting images across styles and artists
- **ArtEmis** — human-annotated emotional responses to paintings

Together they provide the image–emotion pairs used for training.

---

## How It Works

The system is built on a dual-encoder architecture using a pre-trained CLIP model.

1. An **image encoder** converts a painting into a feature vector
2. A **text encoder** converts an emotion word into a feature vector
3. Both vectors are passed through **projection layers** into a shared embedding space
4. **Cosine similarity** is computed between the two vectors
5. A **coherence score** between 0 and 1 is returned

Higher scores indicate stronger alignment between the painting and the emotion.

---

## Training

The model is trained using **transfer learning**:

- Start with pre-trained CLIP weights
- Freeze the encoder layers initially (linear probing)
- Train only the projection layers
- Optionally unfreeze deeper layers for fine-tuning

This preserves general visual and language knowledge while adapting the model to the emotion-matching task.

**Loss function** — symmetric contrastive loss over batches of image–emotion pairs. Correct pairs are pulled together in the embedding space; incorrect pairs are pushed apart. The final loss is the average of image-to-text and text-to-image losses.

The current training configuration fine-tunes the final visual transformer
blocks and visual projection with CLIP's symmetric multi-positive contrastive
loss. The text encoder remains frozen so the adapted image representation
stays aligned with unseen emotion words for zero-shot evaluation. Multiple
emotion annotations for the same image are treated as positives rather than
false negatives. Evaluation uses an art-specific prompt ensemble, including
contextual emotion descriptions rather than only emotion names. This follows
the prompt-sensitivity findings of Widhoelzl and Takmaz, “Decoding Emotions in
Abstract Art” (2024, arXiv:2405.06319). The source `pairs.json` is never
regenerated automatically when it already exists.

On Kaggle, training automatically uses every visible CUDA GPU through
DataParallel and runs fast image decoding/preprocessing in parallel workers.
The input pipeline can be tuned without editing code:

```bash
TRAIN_NUM_WORKERS=8 TRAIN_PREFETCH_FACTOR=4 TRAIN_BATCH_SIZE=64 python src/train.py
```

Keep the training batch size divisible by the number of visible GPUs so each
GPU receives work on every training step. Set `TRAIN_NUM_WORKERS=0` when the
runtime does not support worker processes.

General evaluation uses the same seen-emotion and image-disjoint training
split as training. Strict zero-shot evaluation is reported separately on the
held-out emotions. The pair-matching threshold is selected to maximize F1 on
seen validation data, then reused for zero-shot evaluation; the fixed `0.5`
cutoff is not meaningful for temperature-scaled CLIP logits.

Run `src/evaluate.py` before `src/zero-short-evaluation.py` so the seen-
validation threshold is available; zero-shot evaluation fails explicitly when
that calibration is missing rather than reporting a misleading 50% accuracy.

To train and evaluate five independent seeds while keeping the data split fixed:

```bash
python src/evaluate_multiple_runs.py
```

The script runs training, seen-validation evaluation, and strict zero-shot
evaluation for each seed. It stores checkpoints and per-run results under
`data/multi_run_results/`, then writes aggregate mean and standard deviation
to `aggregate_results.json` and `aggregate_metrics.csv`. Choose a new or empty
output directory with `--output-dir` for each experiment; change the seeds or
split with `--seeds` and `--split-seed`. By default, training samples less
frequent emotion records more often (`--class-weight-power 0.5`); use
`--class-weight-power 0` to run the ordinary shuffled-sampling comparison.

### FeelingBlue dataset mode

The same model and training loop can use FeelingBlue's derived relative-score
CSV. Set `Config.DATASET_NAME` to `"feelingblue"` in `utils/config.py`, then set
`Config.FEELINGBLUE_ROOT` to the Kaggle input folder. The expected layout is:

```text
<FeelingBlue root>/
└── corpora/
    ├── feelingblue_relative_scores.csv
    └── wikiart/
        └── <image files referenced by the CSV>
```

In a Kaggle Notebook, set these before importing project modules or starting
the pipeline:

```python
import os
os.environ["CLIP_DATASET_NAME"] = "feelingblue"
os.environ["FEELINGBLUE_ROOT"] = "/kaggle/input/<your-feelingblue-dataset>"
```

Alternatively, set `FEELINGBLUE_SCORE_FILE` and `FEELINGBLUE_IMAGE_DIR`
environment variables to the exact paths. FeelingBlue scores are used as
relative rankings: training compares images for the same emotion, and
validation reports macro Spearman correlation and pairwise ranking accuracy.
Images are split before training to prevent an image appearing in both train
and validation. FeelingBlue does not run the ArtEmis held-out-emotion
zero-shot evaluation because its score task uses the emotions during training.

Run the same multi-run entry point:

```bash
python src/evaluate_multiple_runs.py
```

It trains each seed and evaluates FeelingBlue ranking metrics, writing outputs
under `/kaggle/working/feelingblue_multi_run_results/` on Kaggle (or
`data/feelingblue_multi_run_results/` locally) by default. Change
`Config.DATASET_NAME` back to `"artemis"` to use the WikiArt–ArtEmis pipeline.

---

## Zero-Shot Capability

During training, the model sees a fixed set of emotions such as joy, sadness, anger, fear, and awe. At inference, it can score unseen emotions like `serenity`, `loneliness`, or `melancholy` by encoding them into the same embedding space — no retraining required.

This works because the model learns the underlying meaning of emotions rather than memorizing fixed labels.

Zero-shot training removes every image containing a held-out emotion from the
training split, including that image's other emotion record. This prevents
image-level leakage between seen-emotion training and unseen-emotion evaluation.

---

## Output

| Output           | Description                                      |
|------------------|--------------------------------------------------|
| Coherence score  | Float between 0 and 1 for any image–emotion pair |
| Ranked retrieval | Top-k paintings sorted by emotional alignment    |
| Zero-shot        | Works on emotions not seen during training       |

---
