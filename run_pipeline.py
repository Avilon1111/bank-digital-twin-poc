import argparse

from src.pipeline import run_full_pipeline


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config-dir",
        default="synthetic_config",
    )

    parser.add_argument(
        "--output-dir",
        default="synthetic_output",
    )

    parser.add_argument(
        "--final-dir",
        default="final_coursework_outputs",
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
        "--overwrite-config",
        action="store_true",
    )

    args = parser.parse_args()

    result = run_full_pipeline(
        model_artifacts_dir=args.model_artifacts_dir,
        config_dir=args.config_dir,
        output_dir=args.output_dir,
        final_dir=args.final_dir,
        random_state=args.random_state,
        overwrite_config=args.overwrite_config,
    )

    print("\n=== Pipeline completed ===")
    print(f"PD output rows: {len(result['pd_output'])}")
    print(f"Loans calculation rows: {len(result['loans_calculation_layer'])}")
    print(f"Scenario bank rows: {len(result['scenario_bank_results'])}")

    print("\nQuality checks:")
    print(result["quality_checks"])


if __name__ == "__main__":
    main()