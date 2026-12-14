if __name__ == "__main__":
    print("Startup: importing configuration...", flush=True)
    from utils.config import Config

    print(
        f"Startup: Kaggle={Config.IS_KAGGLE} | "
        f"CUDA available={__import__('torch').cuda.is_available()}",
        flush=True,
    )
    if Config.DATASET_NAME in {"artemis", "emoart"} and not Config.DATA_FILE.exists():
        from src.preprocess import preprocess

        print("Startup: dataset manifest missing; preprocessing...", flush=True)
        preprocess()

    from src.evaluate_multiple_runs import main as run_experiments

    print(
        f"Startup: running training seeds {Config.TRAINING_SEEDS} "
        f"for dataset '{Config.DATASET_NAME}'.",
        flush=True,
    )
    run_experiments()
