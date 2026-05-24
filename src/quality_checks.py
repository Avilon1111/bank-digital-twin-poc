import pandas as pd


def run_quality_checks(result):
    checks = []

    def add(check, status, details=""):
        checks.append({
            "check": check,
            "status": "OK" if status else "FAIL",
            "details": details,
        })

    pd_output = result["pd_output"]
    compact = result["compact_n1_table"]
    scenario_bank_results = result["scenario_bank_results"]
    source_mapping = result["source_mapping"]

    required_pd = ["client_id", "pd_raw", "pd_calibrated", "target_default", "risk_bucket", "risk_segment"]
    add("PD output columns", all(c in pd_output.columns for c in required_pd), f"Required: {required_pd}")
    add("No missing calibrated PD", pd_output["pd_calibrated"].notna().all(), "pd_calibrated should have no NA")
    add("PD range", pd_output["pd_calibrated"].between(0, 1).all(), f"min={pd_output['pd_calibrated'].min()}, max={pd_output['pd_calibrated'].max()}")

    required_n1 = ["N1_0_before", "N1_0_base", "N1_0_moderate_macro", "N1_0_transport_shock", "N1_0_severe_macro"]
    add("Compact N1 columns", all(c in compact.columns for c in required_n1), f"Required: {required_n1}")

    required_scenarios = {"base", "moderate_macro", "transport_shock", "severe_macro"}
    actual_scenarios = set(scenario_bank_results["scenario_name"].astype(str).unique())
    add("All scenarios present", required_scenarios.issubset(actual_scenarios), f"Actual: {sorted(actual_scenarios)}")

    add("Source mapping available", len(source_mapping) > 0, f"Rows={len(source_mapping)}")

    if all(c in compact.columns for c in ["N1_0_severe_macro", "N1_0_moderate_macro"]):
        add("Severe not softer than moderate", (compact["N1_0_severe_macro"] <= compact["N1_0_moderate_macro"]).all(), "N1 severe should be <= moderate")

    checks_df = pd.DataFrame(checks)
    result["quality_checks"] = checks_df
    return checks_df
