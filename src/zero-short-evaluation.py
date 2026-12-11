import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.wikiart.zero_shot_evaluation import evaluate


if __name__ == "__main__":
    evaluate()
