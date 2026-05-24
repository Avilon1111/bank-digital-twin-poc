import argparse
from pathlib import Path

from src.data_loading import load_bki_dataset
from src.features import prepare_train_test_features
from src.pd_model import train_calibrated_pd_model
from src.utils import save_csv, ensure_dir


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="data",
    )

    parser.add_argument(
        "--model-artifacts-dir",
        default="model_artifacts",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not auto-download input data",
    )

    parser.add_argument(
        "--train-parts",
        type=int,
        default=3,
        help="Number of train parquet parts to load. Default: 3",
    )

    parser.add_argument(
        "--test-parts",
        type=int,
        default=2,
        help="Number of test parquet parts to load. Default: 2",
    )

    args = parser.parse_args()

    artifacts_dir = Path(args.model_artifacts_dir)
    ensure_dir(artifacts_dir)

    train_history, test_history, target = load_bki_dataset(
        data_dir=args.data_dir,
        auto_download=not args.no_download,
        train_parts=args.train_parts,
        test_parts=args.test_parts,
    )

    train_data_target, test_data, feature_cols, encoded_features = prepare_train_test_features(
        train_history,
        test_history,
        target,
    )

    pd_result = train_calibrated_pd_model(
        train_data_target=train_data_target,
        feature_cols=feature_cols,
        random_state=args.random_state,
    )

    save_csv(
        pd_result.pd_output,
        artifacts_dir / "01_pd_output.csv",
    )

    save_csv(
        pd_result.calibration_table,
        artifacts_dir / "02_calibration_table.csv",
    )

    save_csv(
        pd_result.metrics,
        artifacts_dir / "18_pd_metrics_for_coursework.csv",
    )

    save_csv(
        pd_result.brier_baseline,
        artifacts_dir / "19_brier_baseline_comparison.csv",
    )

    print("\n=== Model training completed ===")
    print(f"Artifacts saved to: {artifacts_dir.resolve()}")
    print(f"PD output rows: {len(pd_result.pd_output)}")
    print("\nMetrics:")
    print(pd_result.metrics)


if __name__ == "__main__":
    main()