from pathlib import Path
import numpy as np
import pandas as pd

from .synthetic_config import create_default_synthetic_config, load_synthetic_config
from .synthetic_0409303 import build_all_synthetic_sources
from .calculation_layer import add_calculation_layer, aggregate_n1_components
from .scenarios import run_all_scenarios
from .reporting import make_bank_result_view, make_compact_n1_table, build_and_save_final_outputs
from .quality_checks import run_quality_checks
from .utils import save_csv, ensure_dir


def load_model_artifacts(model_artifacts_dir="model_artifacts"):
    model_artifacts_dir = Path(model_artifacts_dir)

    required_files = {
        "pd_output": model_artifacts_dir / "01_pd_output.csv",
        "calibration_table": model_artifacts_dir / "02_calibration_table.csv",
        "metrics": model_artifacts_dir / "18_pd_metrics_for_coursework.csv",
        "brier_baseline": model_artifacts_dir / "19_brier_baseline_comparison.csv",
    }

    missing = [
        str(path)
        for path in required_files.values()
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Не найдены артефакты обученной модели. "
            "Сначала запусти: python train_model.py. "
            "Отсутствуют файлы: "
            + ", ".join(missing)
        )

    return {
        "pd_output": pd.read_csv(required_files["pd_output"]),
        "calibration_table": pd.read_csv(required_files["calibration_table"]),
        "metrics": pd.read_csv(required_files["metrics"]),
        "brier_baseline": pd.read_csv(required_files["brier_baseline"]),
    }


def run_full_pipeline(
    model_artifacts_dir="model_artifacts",
    config_dir="synthetic_config",
    output_dir="synthetic_output",
    final_dir="final_coursework_outputs",
    random_state=42,
    overwrite_config=False,
):
    print("1/7 Loading model artifacts...")
    output_dir = Path(output_dir)
    final_dir = Path(final_dir)

    ensure_dir(output_dir)
    ensure_dir(final_dir)

    model_artifacts = load_model_artifacts(
        model_artifacts_dir=model_artifacts_dir,
    )


    pd_output = model_artifacts["pd_output"]
    calibration_table = model_artifacts["calibration_table"]
    metrics = model_artifacts["metrics"]
    brier_baseline = model_artifacts["brier_baseline"]

    print("2/7 Creating/loading synthetic config...")

    create_default_synthetic_config(
        config_dir=config_dir,
        overwrite=overwrite_config,
    )

    cfg = load_synthetic_config(
        config_dir=config_dir,
    )
    print("3/7 Building synthetic 0409303-like sources...")

    rng = np.random.default_rng(random_state)

    synthetic = build_all_synthetic_sources(
        pd_output,
        cfg,
        rng,
    )

    print("4/7 Building calculation layer...")

    loans_calc = add_calculation_layer(
        contracts=synthetic["contracts"],
        collateral=synthetic["collateral"],
        debt=synthetic["debt"],
        interest_claims=synthetic["interest_claims"],
        commitments=synthetic["commitments"],
        cfg=cfg,
    )

    print("5/7 Aggregating base N1 components...")

    base_components = aggregate_n1_components(
        loans_calc,
        synthetic["banks"],
    )

    print("6/7 Running scenarios...")

    scenario_loans, scenario_bank_results = run_all_scenarios(
        loans_calc,
        base_components,
        cfg,
    )

    bank_result_view = make_bank_result_view(
        base_components,
        scenario_bank_results,
    )

    compact_n1_table = make_compact_n1_table(
        bank_result_view,
    )

    result = {
        "cfg": cfg,

        "pd_output": pd_output,
        "metrics": metrics,
        "brier_baseline": brier_baseline,
        "calibration_table": calibration_table,

        "banks": synthetic["banks"],
        "pd_output_with_bank": synthetic["pd_output_with_bank"],
        "borrowers_0409303_like": synthetic["borrowers"],
        "contracts_0409303_like": synthetic["contracts"],
        "collateral_0409303_like": synthetic["collateral"],
        "debt_0409303_like": synthetic["debt"],
        "interest_claims_0409303_like": synthetic["interest_claims"],
        "commitments_0409303_like": synthetic["commitments"],
        "debt_service_0409303_like": synthetic["service"],

        "loans_calculation_layer": loans_calc,
        "base_n1_components": base_components,
        "scenario_loans": scenario_loans,
        "scenario_bank_results": scenario_bank_results,
        "bank_result_view": bank_result_view,
        "compact_n1_table": compact_n1_table,
        "source_mapping": cfg["source_mapping"],
    }

    print("7/7 Saving outputs and quality checks...")
    
    save_csv(result["pd_output"], output_dir / "01_pd_output.csv")
    save_csv(result["calibration_table"], output_dir / "02_calibration_table.csv")
    save_csv(result["banks"], output_dir / "03_banks_synthetic_reporting.csv")
    save_csv(result["borrowers_0409303_like"], output_dir / "04_borrowers_0409303_like.csv")
    save_csv(result["contracts_0409303_like"], output_dir / "05_contracts_0409303_like.csv")
    save_csv(result["collateral_0409303_like"], output_dir / "06_collateral_0409303_like.csv")
    save_csv(result["debt_0409303_like"], output_dir / "07_debt_0409303_like.csv")
    save_csv(result["interest_claims_0409303_like"], output_dir / "08_interest_claims_0409303_like.csv")
    save_csv(result["commitments_0409303_like"], output_dir / "09_commitments_0409303_like.csv")
    save_csv(result["debt_service_0409303_like"], output_dir / "10_debt_service_0409303_like.csv")
    save_csv(result["loans_calculation_layer"], output_dir / "11_loans_calculation_layer.csv")
    save_csv(result["base_n1_components"], output_dir / "12_base_n1_components.csv")
    save_csv(result["scenario_bank_results"], output_dir / "13_scenario_bank_results.csv")
    save_csv(result["bank_result_view"], output_dir / "14_bank_result_view.csv")
    save_csv(result["compact_n1_table"], output_dir / "15_compact_n1_table.csv")
    save_csv(result["source_mapping"], output_dir / "16_source_mapping.csv")
    save_csv(result["metrics"], output_dir / "18_pd_metrics_for_coursework.csv")
    save_csv(result["brier_baseline"], output_dir / "19_brier_baseline_comparison.csv")

    for scenario_name, loans_s in scenario_loans.items():
        save_csv(
            loans_s,
            output_dir / f"scenario_loans_{scenario_name}.csv",
        )

    result["final_outputs"] = build_and_save_final_outputs(
        result,
        final_dir=final_dir,
    )

    checks = run_quality_checks(result)
    result["quality_checks"] = checks

    save_csv(
        checks,
        final_dir / "00_quality_checks.csv",
    )

    return result