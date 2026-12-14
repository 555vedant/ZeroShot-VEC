import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEBAPP_DIR = PROJECT_ROOT / "webapp"
LOCAL_WIKIART_PATH = PROJECT_ROOT / "data" / "Wikiart"
LOCAL_ARTEMIS_PATH = PROJECT_ROOT / "data" / "artemis"
LOCAL_WORK_DIR = PROJECT_ROOT / "data"


def is_kaggle():
    return os.path.exists("/kaggle/input")


def is_colab():
    try:
        from IPython import get_ipython

        shell = get_ipython()
        if shell is None:
            return False
        return "google.colab" in str(type(shell))
    except Exception:
        return False


def resolve_local_wikiart_path() -> Path:
    """Resolve the WikiArt directory from the repository's configured data location."""
    candidates = [
        LOCAL_WIKIART_PATH,
        PROJECT_ROOT / "data" / "wikiart",
        PROJECT_ROOT / "data" / "WikiArt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def _find_kaggle_feelingblue_paths(input_dir, fallback_image_dir=None):
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        return None

    score_files = sorted(
        dataset_dir / "corpora" / "feelingblue_relative_scores.csv"
        for dataset_dir in input_dir.iterdir()
        if dataset_dir.is_dir()
        and (dataset_dir / "corpora" / "feelingblue_relative_scores.csv").is_file()
    )
    if not score_files:
        return None

    preferred = [
        path for path in score_files
        if "feelingblue" in path.parents[1].name.lower()
    ]
    if len(preferred) == 1:
        score_file = preferred[0]
    elif len(score_files) == 1:
        score_file = score_files[0]
    else:
        raise ValueError(
            "Multiple FeelingBlue score files were found under /kaggle/input. "
            "Set FEELINGBLUE_SCORE_FILE and FEELINGBLUE_IMAGE_DIR explicitly."
        )

    image_candidates = [
        score_file.parent / "wikiart",
        score_file.parent / "WikiArt",
    ]
    if fallback_image_dir is not None:
        image_candidates.append(Path(fallback_image_dir))
    image_dir = next(
        (path for path in image_candidates if path.is_dir()),
        image_candidates[0],
    )
    return score_file, image_dir


def _configured_training_seeds(value):
    try:
        seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise ValueError("TRAINING_SEEDS must be comma-separated integers.") from error
    if not seeds:
        return (42, 43, 44, 45, 46)
    if len(seeds) != len(set(seeds)):
        raise ValueError("TRAINING_SEEDS must not contain duplicates.")
    return seeds


class Config:

    # Select "artemis" or "feelingblue" for the shared training pipeline.
    DATASET_NAME = os.getenv("CLIP_DATASET_NAME", "feelingblue").strip().lower()
    if DATASET_NAME not in {"artemis", "feelingblue"}:
        raise ValueError(
            "CLIP_DATASET_NAME must be either 'artemis' or 'feelingblue'."
        )

    # ENV DETECTION
    IS_KAGGLE = is_kaggle()
    IS_COLAB = is_colab()

    # PATHS
    if IS_KAGGLE:
        BASE_PATH = Path("/kaggle/input/wikiart")
        ARTEMIS_PATH = Path("/kaggle/input/artemis-dataset")
        WORK_DIR = Path("/kaggle/working")
        INPUT_MODEL_DIR = Path("/kaggle/input")

    elif IS_COLAB:
        BASE_PATH = Path("/root/.cache/kagglehub/datasets/steubk/wikiart/versions/1")
        ARTEMIS_PATH = Path("/root/.cache/kagglehub/datasets/samamostafa03/artemis-dataset/versions/1")
        WORK_DIR = Path("/content")
        INPUT_MODEL_DIR = WORK_DIR

    else:
        BASE_PATH = resolve_local_wikiart_path()
        ARTEMIS_PATH = LOCAL_ARTEMIS_PATH
        WORK_DIR = LOCAL_WORK_DIR
        INPUT_MODEL_DIR = WORK_DIR

    if os.getenv("CLIP_RUN_OUTPUT_DIR"):
        WORK_DIR = Path(os.environ["CLIP_RUN_OUTPUT_DIR"]).expanduser().resolve()
        INPUT_MODEL_DIR = WORK_DIR

    @staticmethod
    def _prefer_webapp(default_path: Path, webapp_name: str) -> Path:
        webapp_path = WEBAPP_DIR / webapp_name
        if default_path.exists():
            return default_path
        if webapp_path.exists():
            return webapp_path
        return default_path

    DATA_FILE = Path(
        os.getenv(
            "CLIP_DATA_FILE",
            str(_prefer_webapp(WORK_DIR / "pairs.json", "pairs.json")),
        )
    )
    _feelingblue_root_override = os.getenv("FEELINGBLUE_ROOT")
    _feelingblue_score_override = os.getenv("FEELINGBLUE_SCORE_FILE")
    _feelingblue_image_override = os.getenv("FEELINGBLUE_IMAGE_DIR")
    _discovered_feelingblue = (
        _find_kaggle_feelingblue_paths(Path("/kaggle/input"), BASE_PATH)
        if IS_KAGGLE
        and not _feelingblue_root_override
        and not _feelingblue_score_override
        else None
    )

    if _feelingblue_root_override:
        FEELINGBLUE_ROOT = Path(_feelingblue_root_override).expanduser()
    elif _discovered_feelingblue:
        FEELINGBLUE_ROOT = _discovered_feelingblue[0].parents[1]
    elif _feelingblue_score_override:
        FEELINGBLUE_ROOT = Path(_feelingblue_score_override).expanduser().parents[1]
    else:
        FEELINGBLUE_ROOT = PROJECT_ROOT / "data" / "FeelingBlue"

    FEELINGBLUE_SCORE_FILE = Path(
        _feelingblue_score_override
        or (
            _discovered_feelingblue[0]
            if _discovered_feelingblue
            else FEELINGBLUE_ROOT / "corpora" / "feelingblue_relative_scores.csv"
        )
    ).expanduser()
    if _feelingblue_image_override:
        FEELINGBLUE_IMAGE_DIR = Path(_feelingblue_image_override).expanduser()
    elif _discovered_feelingblue:
        FEELINGBLUE_IMAGE_DIR = _discovered_feelingblue[1]
    else:
        _feelingblue_image_candidates = [
            FEELINGBLUE_SCORE_FILE.parent / "wikiart",
            FEELINGBLUE_SCORE_FILE.parent / "WikiArt",
            BASE_PATH,
        ]
        FEELINGBLUE_IMAGE_DIR = next(
            (
                path
                for path in _feelingblue_image_candidates
                if path.is_dir()
            ),
            _feelingblue_image_candidates[0],
        )

    DATASET_WORK_DIR = (
        WORK_DIR / "feelingblue"
        if DATASET_NAME == "feelingblue" and not os.getenv("CLIP_RUN_OUTPUT_DIR")
        else WORK_DIR
    )
    OUTPUT_MODELS_DIR = DATASET_WORK_DIR / "models"
    OUTPUT_LOGS_DIR = DATASET_WORK_DIR / "logs"
    OUTPUT_RESULTS_DIR = DATASET_WORK_DIR / "results"
    _default_checkpoint = (
        OUTPUT_MODELS_DIR / "best_model.pt"
        if IS_KAGGLE or DATASET_NAME == "feelingblue"
        else _prefer_webapp(WORK_DIR / "clip_model.pth", "clip_model.pth")
    )
    CHECKPOINT_FILE = Path(
        os.getenv("CLIP_CHECKPOINT_PATH", str(_default_checkpoint))
    )
    REJECTION_CALIBRATION_FILE = WORK_DIR / "rejection_thresholds.json"
    PAINTING_GATE_THRESHOLD = 0.35

    # MODEL
    MODEL_NAME = "openai/clip-vit-base-patch32"
    IMAGE_SIZE = 224
    TEXT_MAX_LENGTH = 77

    # TRAINING
    BATCH_SIZE = int(os.getenv("TRAIN_BATCH_SIZE", "64"))
    EPOCHS = int(os.getenv("TRAIN_EPOCHS", "5"))
    RESUME_ADDITIONAL_EPOCHS = os.getenv("RESUME_ADDITIONAL_EPOCHS", "0") == "1"
    CHECKPOINT_INTVAL = 5
    # Adapt the image encoder to art while keeping CLIP's language space intact.
    FINE_TUNING_STRATEGY = "visual_finetune"
    FREEZE_TEXT_ENCODER = True
    FREEZE_TEXT_PROJECTION = True
    VISUAL_TRAIN_LAST_N_BLOCKS = 6
    LR = 1e-5
    VAL_SPLIT = 0.2
    TRAINING_CHECKPOINT_FILE = OUTPUT_MODELS_DIR / "latest_checkpoint.pt"
    TRAINING_LOG_FILE = OUTPUT_LOGS_DIR / "training_history.csv"
    EVALUATION_RESULTS_FILE = OUTPUT_RESULTS_DIR / "evaluation_results.json"
    SPLIT_SEED = int(os.getenv("SPLIT_SEED", "42"))
    NEGATIVE_SEED = int(os.getenv("NEGATIVE_SEED", "123"))
    TRAINING_SEEDS = _configured_training_seeds(
        os.getenv("TRAINING_SEEDS", "42,43,44,45,46")
    )

    TEMPERATURE = 0.07
    LOSS_TYPE = "multi_positive_contrastive"
    HARD_NEGATIVE_WEIGHT = 0.1
    HARD_NEGATIVE_MARGIN = 0.05
    CLASS_WEIGHT_POWER = float(os.getenv("CLASS_WEIGHT_POWER", "0.5"))
    CLASS_WEIGHT_MAX = float(os.getenv("CLASS_WEIGHT_MAX", "4.0"))
    WARMUP_RATIO = 0.1
    SCHEDULER = "cosine"
    EARLY_STOPPING_ENABLED = False
    EARLY_STOPPING_PATIENCE = 5

    MIXED_PRECISION = True
    GRADIENT_CLIP_NORM = 1.0
    WEIGHT_DECAY = 0.001
    BACKBONE_LR_MULTIPLIER = 0.2

    # PERFORMANCE
    MULTI_GPU = True
    GPU_IDS = None  # None means use every CUDA device visible to PyTorch.
    TF32 = True

    # Image decoding and CLIP preprocessing happen on the host. Kaggle's
    # default uses workers so both GPUs are not starved by the input pipeline.
    _default_workers = min(8, max(2, os.cpu_count() or 2))
    NUM_WORKERS = int(os.getenv("TRAIN_NUM_WORKERS", str(_default_workers)))
    PREFETCH_FACTOR = int(os.getenv("TRAIN_PREFETCH_FACTOR", "4"))
    PIN_MEMORY = True
    PERSISTENT_WORKERS = os.getenv(
        "TRAIN_PERSISTENT_WORKERS",
        "1",
    ) == "1"
    NON_BLOCKING = True
    DROP_LAST_MULTI_GPU_TRAIN = True

    # Separate eval/index batch sizes to keep GPU busy during inference-heavy loops.
    EVAL_BATCH_SIZE = max(BATCH_SIZE, 64)
    INDEX_BATCH_SIZE = 128

    # SEARCH
    SEARCH_TOP_K = 5

    # ZERO-SHOT EVALUATION
    # If set, strict zero-shot split uses these as holdout labels.
    ZERO_SHOT_HOLDOUT_EMOTIONS = None
    # Auto-holdout controls (used only when ZERO_SHOT_HOLDOUT_EMOTIONS is None).
    ZERO_SHOT_HOLDOUT_RATIO = 0.2
    ZERO_SHOT_HOLDOUT_MIN_COUNT = 1
    ZERO_SHOT_MIN_HOLDOUT_EMOTIONS = 1
    ZERO_SHOT_SPLIT_SEED = int(
        os.getenv("ZERO_SHOT_SPLIT_SEED", str(SPLIT_SEED))
    )
    PROMPT_TEMPLATES = (
        "a painting that evokes {emotion}",
        "an artwork expressing {emotion}",
        "a painting conveying a feeling of {emotion}",
        "an artwork associated with {emotion}",
    )
    # Art-specific descriptions follow the prompt-ensemble strategy used in
    # CLIP-based abstract-art emotion studies.
    EMOTION_DESCRIPTIONS = {
        "awe": "a painting with a sense of wonder and vastness",
        "anger": "a painting with intense conflict and aggression",
        "amusement": "a painting with playful and humorous energy",
        "contentment": "a painting with calm, peaceful satisfaction",
        "disgust": "a painting with repulsion and disturbing imagery",
        "excitement": "a painting with energetic, thrilling movement",
        "fear": "a painting with danger, anxiety, and tension",
        "sadness": "a painting with sorrow, loss, and melancholy",
        "something_else": "a painting expressing an unusual or uncategorized feeling",
    }
