import numpy as np
import pandas as pd

from .utils import clip_series, safe_divide
from .synthetic_0409303 import assign_quality_category


def get_scenario_names(cfg):
    return cfg["scenario_global_params"]["scenario_name"].dropna().astype(str).tolist()


def worsen_debt_service_quality(series, steps=1):
    order = ["good", "medium", "weak", "bad"]
    rank = {v: i for i, v in enumerate(order)}

    def worsen(value):
        value = str(value)
        if value not in rank:
            return value
        return order[min(rank[value] + steps, len(order) - 1)]

    return series.apply(worsen)


def apply_transport_field_level_shock(df):
    out = df.copy()
    is_transport = out["sector"].astype(str).eq("transport")

    if is_transport.sum() == 0:
        return out

    transport_score = 0.85
    overdue_add = 0.12 * transport_score

    out.loc[is_transport, "overdue_share_scenario"] = np.clip(
        out.loc[is_transport, "overdue_share_scenario"] + overdue_add,
        0.0,
        0.95,
    )

    out.loc[is_transport, "principal_overdue_scenario"] = (
        out.loc[is_transport, "ead_proxy"] * out.loc[is_transport, "overdue_share_scenario"]
    )
    out.loc[is_transport, "principal_current_scenario"] = (
        out.loc[is_transport, "ead_proxy"] - out.loc[is_transport, "principal_overdue_scenario"]
    )
    out.loc[is_transport, "ead_proxy_scenario"] = out.loc[is_transport, "ead_proxy"]

    out.loc[is_transport, "debt_service_quality_scenario"] = worsen_debt_service_quality(
        out.loc[is_transport, "debt_service_quality_scenario"], steps=1
    )

    out.loc[is_transport, "accepted_collateral_value_principal_scenario"] = (
        out.loc[is_transport, "accepted_collateral_value_principal_scenario"] * 0.92
    )

    out.loc[is_transport, "pd_scenario"] = np.clip(
        out.loc[is_transport, "pd_calibrated"] * (1.0 + transport_score),
        0.0,
        1.0,
    )

    out.loc[is_transport, "lgd_scenario"] = np.clip(
        out.loc[is_transport, "lgd_proxy"] + 0.04,
        0.0,
        1.0,
    )

    out["transport_stress_score"] = 0.0
    out.loc[is_transport, "transport_stress_score"] = transport_score

    return out


def apply_scenario(loans_calc, scenario_name, cfg):
    """
    base = базовый модельный пересчёт без макро- и отраслевого шока.
    Поэтому N1_base может отличаться от N1_before.
    """
    df = loans_calc.copy()

    global_params = cfg["scenario_global_params"].set_index("scenario_name").to_dict("index")
    global_pd_multiplier = float(global_params[scenario_name]["global_pd_multiplier"])

    sector_params = cfg["scenario_sector_multipliers"]
    sector_mult_map = sector_params[sector_params["scenario_name"] == scenario_name].set_index("sector")["pd_multiplier"].to_dict()
    lgd_add_map = sector_params[sector_params["scenario_name"] == scenario_name].set_index("sector")["lgd_add"].to_dict()

    df["sector_pd_multiplier"] = df["sector"].map(sector_mult_map).fillna(1.0).astype(float)
    df["sector_lgd_add"] = df["sector"].map(lgd_add_map).fillna(0.0).astype(float)

    df["principal_current_scenario"] = df["principal_current"]
    df["principal_overdue_scenario"] = df["principal_overdue"]
    df["ead_proxy_scenario"] = df["ead_proxy"]
    df["accepted_collateral_value_principal_scenario"] = df["accepted_collateral_value_principal"].fillna(0)
    df["debt_service_quality_scenario"] = df["debt_service_quality"]

    df["pd_scenario"] = clip_series(
        df["pd_calibrated"] * global_pd_multiplier * df["sector_pd_multiplier"],
        0.0,
        1.0,
    )

    df["lgd_scenario"] = clip_series(
        df["lgd_proxy"] + df["sector_lgd_add"],
        0.15,
        0.90,
    )

    df["overdue_share_scenario"] = clip_series(
        safe_divide(df["principal_overdue"].values, df["ead_proxy"].values)
        + (df["pd_scenario"].values - df["pd_calibrated"].values) * 0.65,
        0.0,
        0.95,
    )

    if scenario_name == "transport_shock":
        standard = df.copy()
        df = apply_transport_field_level_shock(df)
        non_transport = ~df["sector"].astype(str).eq("transport")

        for col in [
            "pd_scenario", "lgd_scenario", "overdue_share_scenario",
            "principal_current_scenario", "principal_overdue_scenario",
            "ead_proxy_scenario", "accepted_collateral_value_principal_scenario",
            "debt_service_quality_scenario",
        ]:
            df.loc[non_transport, col] = standard.loc[non_transport, col]

    restructuring_scenario = df["quality_category"].isin(["III", "IV", "V"]).astype(int).values
    bad_service = df["debt_service_quality_scenario"].astype(str).eq("bad").values
    restructuring_scenario = np.maximum(restructuring_scenario, bad_service.astype(int))

    bankruptcy_scenario = ((df["pd_scenario"] >= 0.55) | (df["quality_category"].eq("V"))).astype(int).values

    quality_scenario = assign_quality_category(
        df["pd_scenario"].values,
        df["target_default"].values,
        restructuring_scenario,
        bankruptcy_scenario,
        df["overdue_share_scenario"].values,
    )

    df["quality_category_scenario"] = quality_scenario

    reserve_params = cfg["reserve_rates"].set_index("quality_category").to_dict("index")
    risk_weight_map = cfg["risk_weights"].set_index("quality_category")["risk_weight"].to_dict()
    addon_map = cfg["risk_addons"].set_index("quality_category")["addon_rate"].to_dict()

    q = pd.Series(quality_scenario, index=df.index)

    df["reserve_rate_scenario"] = q.map(lambda x: reserve_params[x]["reserve_rate"]).values
    df["reserve_floor_rate_scenario"] = q.map(lambda x: reserve_params[x]["reserve_floor_rate"]).values

    uncovered_reserve = (
        np.maximum(df["ead_proxy_scenario"] - df["accepted_collateral_value_principal_scenario"].fillna(0), 0)
        * df["reserve_rate_scenario"]
    )

    floor_reserve = df["ead_proxy_scenario"] * df["reserve_floor_rate_scenario"]
    df["reserve_scenario_with_collateral"] = np.maximum(uncovered_reserve, floor_reserve)

    df["risk_weight_scenario"] = q.map(risk_weight_map).values
    msp_discount = np.where((df["borrower_size"].eq("MSP")) & (q.isin(["I", "II"])), 0.85, 1.00)
    df["risk_weight_scenario"] = df["risk_weight_scenario"] * msp_discount

    df["rwa_credit_scenario"] = df["ead_proxy_scenario"] * df["risk_weight_scenario"]
    df["rwa_commitment_scenario"] = df["commitment_credit_equivalent"] * df["risk_weight_scenario"]
    df["risk_addon_amount_scenario"] = df["ead_proxy_scenario"] * q.map(addon_map).values
    df["scenario_name"] = scenario_name

    return df


def aggregate_n1_components_for_scenario(loans_scenario, base_components, scenario_name):
    agg = loans_scenario.groupby("bank_id").agg(
        reserve_scenario_with_collateral=("reserve_scenario_with_collateral", "sum"),
        rwa_credit_scenario=("rwa_credit_scenario", "sum"),
        rwa_commitment_scenario=("rwa_commitment_scenario", "sum"),
        risk_addon_amount_scenario=("risk_addon_amount_scenario", "sum"),
        loans_count=("loan_id", "count"),
        defaults_count=("target_default", "sum"),
    ).reset_index()

    result = agg.merge(base_components, on="bank_id", how="left")

    result["actual_reserve_base"] = result["actual_reserve"]
    result["additional_reserve"] = np.maximum(
        result["reserve_scenario_with_collateral"] - result["actual_reserve_base"],
        0.0,
    )

    result["capital_reduction"] = result["additional_reserve"]

    result["K0_total_capital_after"] = np.maximum(result["K0_total_capital_before"] - result["additional_reserve"], 0.0)
    result["K1_base_capital_after"] = np.maximum(result["K1_base_capital_before"] - result["additional_reserve"], 0.0)
    result["K2_core_capital_after"] = np.maximum(result["K2_core_capital_before"] - result["additional_reserve"], 0.0)

    delta_denominator = (
        result["rwa_credit_scenario"] - result["rwa_credit_base"]
        + result["rwa_commitment_scenario"] - result["rwa_commitment_base"]
        + result["risk_addon_amount_scenario"] - result["risk_addon_amount_base"]
    )

    result["denominator_n1_0_after"] = np.maximum(result["denominator_n1_0_before"] + delta_denominator, 1.0)
    result["denominator_n1_1_after"] = np.maximum(result["denominator_n1_1_before"] + delta_denominator, 1.0)
    result["denominator_n1_2_after"] = np.maximum(result["denominator_n1_2_before"] + delta_denominator, 1.0)

    result["N1_0_after"] = result["K0_total_capital_after"] / result["denominator_n1_0_after"] * 100
    result["N1_1_after"] = result["K1_base_capital_after"] / result["denominator_n1_1_after"] * 100
    result["N1_2_after"] = result["K2_core_capital_after"] / result["denominator_n1_2_after"] * 100

    result["scenario_name"] = scenario_name

    return result


def run_all_scenarios(loans_calc, base_components, cfg):
    scenario_loans = {}
    scenario_bank_results = []

    for scenario_name in get_scenario_names(cfg):
        loans_s = apply_scenario(loans_calc, scenario_name, cfg)
        bank_s = aggregate_n1_components_for_scenario(loans_s, base_components, scenario_name)

        scenario_loans[scenario_name] = loans_s
        scenario_bank_results.append(bank_s)

    return scenario_loans, pd.concat(scenario_bank_results, ignore_index=True)
