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
| Datasets              | WikiArt, ArtEmis, EmoArt |

---

## Data

```
data/
├── wikiart/       # Painting images
├── artemis/       # Emotion annotations
└── emoart/        # EmoArt annotations and extracted images (optional)
```

- **WikiArt** — painting images across styles and artists
- **ArtEmis** — human-annotated emotional responses to paintings
- **EmoArt** — paintings with dominant-emotion, visual, and affective
  annotations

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
false negatives. EmoArt contributes its annotated `dominant_emotion` labels
to the same image/emotion-pair pipeline. Evaluation uses an art-specific
prompt ensemble, including contextual emotion descriptions rather than only
emotion names. This follows the prompt-sensitivity findings of Widhoelzl and
Takmaz, “Decoding Emotions in Abstract Art” (2024, arXiv:2405.06319).
Existing manifests are not regenerated automatically.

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
split as training for both ArtEmis and EmoArt. Strict zero-shot evaluation is
reported separately on the held-out emotions. The pair-matching threshold is
selected to maximize F1 on seen validation data, then reused for zero-shot
evaluation; the fixed `0.5` cutoff is not meaningful for temperature-scaled
CLIP logits.

The multi-run pipeline trains all configured seeds first, then evaluates each
seed on seen validation and strict zero-shot data. The seen-validation
threshold is available before zero-shot evaluation.

To train and evaluate with the configured seed count while keeping the data
split fixed:

```bash
python src/evaluate_multiple_runs.py --epochs 5
```

By default, the pipeline uses five seeds: `(42, 43, 44, 45, 46)`. Change
`TRAINING_SEEDS` in `utils/config.py` (or set the environment variable before
importing project modules) to configure the runs; set it to `"42"` for one run.
`--epochs` is the total number of epochs for each seed. Each seed starts in its
own fresh run directory, so an older checkpoint cannot silently add to or
replace that seed's requested epoch count. After evaluation, the console prints
per-seed metrics and a mean ± standard deviation summary; no aggregate CSV or
JSON report is created. Checkpoints, training logs, and per-run evaluation
artifacts are still saved in the run directory. By default, runs go into a
timestamped folder under the dataset's `*_multi_run_results` directory; use
`--output-dir` to choose another new or empty directory. Training samples less
frequent emotion records more often (`--class-weight-power 0.5`); use
`--class-weight-power 0` for ordinary shuffled sampling.

To generate paper-ready PNG and vector PDF figures from a completed multi-seed
run, use:

```bash
python src/plot_evaluation_results.py
```

The script selects the latest evaluated run automatically and saves figures in
its `figures/` subdirectory. To select a specific run, pass
`--run-dir /path/to/multi_run_folder`. ArtEmis and EmoArt produce separate
classification and ranking figures; dots show individual seeds and
diamonds/error bars show the mean and sample standard deviation. If zero-shot
result files are missing, the available validation results are still plotted
and the missing coverage is reported; the script never fills in or estimates
missing scores. The plotter plots every seed with a validation result file in
the selected run folder and prints the exact seed IDs included in the figures.
Use `--seeds 42,43` to restrict the plot to specific seeds; explicitly
requested seeds must all have validation result files.

### Dataset-specific modules

Dataset-specific loaders and evaluators are grouped under
`src/datasets/wikiart/`. EmoArt uses the same image/emotion-pair loader,
training loop, validation evaluator, and strict label-held-out zero-shot
evaluator as ArtEmis.

EmoArt preprocessing reads `Annotation.json`, extracts
`description.third_section.dominant_emotion` and `image_path`, resolves
annotations against the extracted image tree, and creates a separate
`emoart_pairs.json` manifest. Unmatched annotations are counted and reported.
The source schema is documented in the
[EmoArt dataset card](https://huggingface.co/datasets/printblue/EmoArt-130k).

The supplied Kaggle download script stores the dataset at
`/kaggle/working/emoart` and extracts archives under `images/`. After running
that download cell, select EmoArt before importing project modules:

```python
import os
os.environ["CLIP_DATASET_NAME"] = "emoart"
```

Then run the multi-seed pipeline from the repository root:

```bash
python src/evaluate_multiple_runs.py --epochs 5
```

The code discovers `/kaggle/working/emoart/Annotation.json` and its sibling
`images/` directory automatically. For a different location, set `EMOART_ROOT`
before importing project modules. The generated pair manifest is written to
the working directory, not into the dataset source.

Select `CLIP_DATASET_NAME=artemis` to use the existing WikiArt–ArtEmis
pipeline.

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
