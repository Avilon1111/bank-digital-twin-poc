from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from .utils import save_csv, ensure_dir


BANK_LABELS = {
    "Bank_1_Conservative": "Консервативный банк",
    "Bank_2_TransportHeavy": "Банк с концентрацией в транспорте",
    "Bank_3_Corporate": "Корпоративный банк",
    "Bank_4_RetailRisk": "Банк с рискованным портфелем",
    "Bank_5_WeakCapital": "Банк со слабым капиталом",
}


def make_bank_result_view(base_components, scenario_bank_results):
    base = base_components[[
        "bank_id", "bank_profile", "loans_count", "borrowers_count", "defaults_count",
        "ead_total", "actual_reserve", "calculated_reserve_with_collateral", "el_model",
        "transport_ead", "problem_ead",
        "K1_base_capital_before", "K2_core_capital_before", "K0_total_capital_before",
        "denominator_1", "denominator_2", "denominator_0",
        "N1_1_before", "N1_2_before", "N1_0_before",
    ]].copy()

    piv_1 = scenario_bank_results.pivot(index="bank_id", columns="scenario_name", values="N1_1_after").add_prefix("N1_1_").reset_index()
    piv_2 = scenario_bank_results.pivot(index="bank_id", columns="scenario_name", values="N1_2_after").add_prefix("N1_2_").reset_index()
    piv_0 = scenario_bank_results.pivot(index="bank_id", columns="scenario_name", values="N1_0_after").add_prefix("N1_0_").reset_index()

    out = base.merge(piv_1, on="bank_id", how="left").merge(piv_2, on="bank_id", how="left").merge(piv_0, on="bank_id", how="left")

    for c in ["ead_total", "actual_reserve", "calculated_reserve_with_collateral", "el_model", "transport_ead", "problem_ead", "K0_total_capital_before", "denominator_0"]:
        out[c + "_bn"] = out[c] / 1e9

    return out


def make_compact_n1_table(bank_result_view):
    cols = [
        "bank_id", "bank_profile", "loans_count", "ead_total_bn", "actual_reserve_bn",
        "K0_total_capital_before_bn", "denominator_0_bn",
        "N1_1_before", "N1_2_before", "N1_0_before",
        "N1_1_base", "N1_2_base", "N1_0_base",
        "N1_1_moderate_macro", "N1_2_moderate_macro", "N1_0_moderate_macro",
        "N1_1_transport_shock", "N1_2_transport_shock", "N1_0_transport_shock",
        "N1_1_severe_macro", "N1_2_severe_macro", "N1_0_severe_macro",
    ]

    out = bank_result_view[[c for c in cols if c in bank_result_view.columns]].copy()

    for c in [c for c in out.columns if c.startswith("N1_")]:
        out[c] = out[c].round(2)

    for c in [c for c in out.columns if c.endswith("_bn")]:
        out[c] = out[c].round(3)

    return out


def build_n1_results_for_coursework(compact_table):
    out = compact_table.copy()
    out["bank_label"] = out["bank_id"].map(BANK_LABELS).fillna(out["bank_id"])

    cols = [
        "bank_id", "bank_label", "bank_profile",
        "N1_0_before", "N1_0_base", "N1_0_moderate_macro",
        "N1_0_transport_shock", "N1_0_severe_macro",
    ]
    out = out[[c for c in cols if c in out.columns]].copy()

    stress_cols = [c for c in ["N1_0_moderate_macro", "N1_0_transport_shock", "N1_0_severe_macro"] if c in out.columns]
    out["min_n1_0_in_stress"] = out[stress_cols].min(axis=1)
    out["violates_minimum_n1_0"] = out["min_n1_0_in_stress"] < 8.0

    if "N1_0_base" in out.columns:
        out["base_effect_pp"] = out["N1_0_base"] - out["N1_0_before"]

        for scenario in ["moderate_macro", "transport_shock", "severe_macro"]:
            col = f"N1_0_{scenario}"
            if col in out.columns:
                out[f"{scenario}_effect_vs_base_pp"] = out[col] - out["N1_0_base"]

    return out


def build_reserve_capital_impact_for_coursework(scenario_bank_results):
    df = scenario_bank_results.copy()
    df["bank_label"] = df["bank_id"].map(BANK_LABELS).fillna(df["bank_id"])

    out = df[[
        "bank_id", "bank_label", "bank_profile", "scenario_name",
        "actual_reserve_base", "reserve_scenario_with_collateral",
        "additional_reserve", "capital_reduction",
        "K0_total_capital_before", "K0_total_capital_after",
        "N1_0_before", "N1_0_after",
    ]].copy()

    for c in [
        "actual_reserve_base", "reserve_scenario_with_collateral", "additional_reserve",
        "capital_reduction", "K0_total_capital_before", "K0_total_capital_after",
    ]:
        out[c + "_bn"] = (out[c] / 1e9).round(3)

    return out


def build_transport_scenario_explanation(loans_calc):
    rows = []

    for bank_id, g in loans_calc.groupby("bank_id"):
        ead_total = g["ead_proxy"].sum()
        transport_ead = g.loc[g["sector"].eq("transport"), "ead_proxy"].sum()

        rows.append({
            "bank_id": bank_id,
            "bank_label": BANK_LABELS.get(bank_id, bank_id),
            "ead_total_bn": round(ead_total / 1e9, 3),
            "transport_ead_bn": round(transport_ead / 1e9, 3),
            "transport_share_in_ead": round(transport_ead / ead_total, 3) if ead_total else 0,
            "transport_shock_pd_multiplier_for_transport": 1.85,
            "transport_shock_lgd_add_for_transport": 0.04,
        })

    return pd.DataFrame(rows)


def plot_calibration_by_bucket(calibration_table, output_path):
    plt.figure(figsize=(10, 6))
    plt.plot(calibration_table["bucket"], calibration_table["avg_pd"], marker="o", label="Прогнозная PD")
    plt.plot(calibration_table["bucket"], calibration_table["real_dr"], marker="o", label="Фактическая дефолтность")
    plt.xlabel("Бакет риска")
    plt.ylabel("PD / фактическая дефолтность")
    plt.title("Калибровка PD по бакетам риска")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    ensure_dir(Path(output_path).parent)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_n1_0_by_scenario(compact_table, output_path):
    scenario_cols = [
        "N1_0_before", "N1_0_base", "N1_0_moderate_macro",
        "N1_0_transport_shock", "N1_0_severe_macro",
    ]
    scenario_cols = [c for c in scenario_cols if c in compact_table.columns]

    compact_table.set_index("bank_id")[scenario_cols].plot(kind="bar", figsize=(14, 7))
    plt.axhline(8.0, linestyle="--", label="Минимум Н1.0 = 8%")
    plt.ylabel("Н1.0, %")
    plt.title("Н1.0 по банкам и сценариям")
    plt.grid(axis="y")
    plt.legend()
    plt.tight_layout()
    ensure_dir(Path(output_path).parent)
    plt.savefig(output_path, dpi=200)
    plt.close()


def build_and_save_final_outputs(result, final_dir="final_coursework_outputs"):
    final_dir = Path(final_dir)
    figures_dir = final_dir / "figures"
    ensure_dir(figures_dir)

    n1_results = build_n1_results_for_coursework(result["compact_n1_table"])
    reserve_impact = build_reserve_capital_impact_for_coursework(result["scenario_bank_results"])
    transport_explanation = build_transport_scenario_explanation(result["loans_calculation_layer"])

    save_csv(n1_results, final_dir / "20_n1_0_results_for_coursework_updated.csv")
    save_csv(reserve_impact, final_dir / "21_reserve_capital_impact_for_coursework_updated.csv")
    save_csv(transport_explanation, final_dir / "27_transport_scenario_explanation.csv")
    save_csv(result["scenario_bank_results"], final_dir / "28_proxy_n1_all_normatives_results.csv")
    save_csv(result["metrics"], final_dir / "18_pd_metrics_for_coursework.csv")
    save_csv(result["brier_baseline"], final_dir / "19_brier_baseline_comparison.csv")
    save_csv(result["calibration_table"], final_dir / "02_calibration_table_normalized.csv")
    save_csv(result["source_mapping"], final_dir / "16_source_mapping.csv")

    plot_calibration_by_bucket(result["calibration_table"], figures_dir / "01_calibration_by_bucket.png")
    plot_n1_0_by_scenario(result["compact_n1_table"], figures_dir / "02_n1_0_by_scenario.png")

    return {
        "n1_results": n1_results,
        "reserve_impact": reserve_impact,
        "transport_explanation": transport_explanation,
    }
