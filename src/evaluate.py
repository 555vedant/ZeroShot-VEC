import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import Config


def evaluate():
    if Config.DATASET_NAME == "feelingblue":
        from src.datasets.feelingblue.evaluation import evaluate as evaluate_dataset
    elif Config.DATASET_NAME == "artemis":
        from src.datasets.wikiart.evaluation import evaluate as evaluate_dataset
    else:
        raise ValueError(f"Unsupported dataset: {Config.DATASET_NAME}")
    return evaluate_dataset()


if __name__ == "__main__":
    evaluate()
