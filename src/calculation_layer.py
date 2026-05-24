import numpy as np
import pandas as pd

from .utils import safe_divide, clip_series


def add_calculation_layer(contracts, collateral, debt, interest_claims, commitments, cfg):
    df = (
        debt
        .merge(contracts[["loan_id", "loan_type", "loan_purpose", "interest_rate_current"]], on="loan_id", how="left")
        .merge(collateral, on="loan_id", how="left")
        .merge(interest_claims, on="loan_id", how="left")
        .merge(commitments, on="loan_id", how="left")
    )

    df["collateral_coverage"] = safe_divide(
        df["accepted_collateral_value_principal"].fillna(0).values,
        df["ead_proxy"].values,
        default=0.0,
    )

    collateral_params = cfg["collateral_params"].set_index("collateral_kind").to_dict("index")
    collateral_lgd_base = df["collateral_kind"].map(lambda x: collateral_params[x]["lgd_base"]).fillna(0.65).astype(float).values

    df["lgd_proxy"] = clip_series(collateral_lgd_base - 0.20 * np.minimum(df["collateral_coverage"].values, 1.0), 0.15, 0.85)
    df["el_model"] = df["pd_calibrated"] * df["lgd_proxy"] * df["ead_proxy"]

    risk_weight_map = cfg["risk_weights"].set_index("quality_category")["risk_weight"].to_dict()
    df["risk_weight_proxy"] = df["quality_category"].map(risk_weight_map).astype(float)

    msp_discount = np.where((df["borrower_size"].eq("MSP")) & (df["quality_category"].isin(["I", "II"])), 0.85, 1.00)
    df["risk_weight_proxy"] = df["risk_weight_proxy"] * msp_discount

    df["rwa_credit"] = df["ead_proxy"] * df["risk_weight_proxy"]
    df["rwa_commitment"] = df["commitment_credit_equivalent"] * df["risk_weight_proxy"]

    addon_map = cfg["risk_addons"].set_index("quality_category")["addon_rate"].to_dict()
    df["risk_addon_amount"] = df["ead_proxy"] * df["quality_category"].map(addon_map).astype(float)

    return df


def aggregate_n1_components(loans_calc, banks):
    agg = loans_calc.groupby("bank_id").agg(
        loans_count=("loan_id", "count"),
        borrowers_count=("borrower_id", "nunique"),
        defaults_count=("target_default", "sum"),
        ead_total=("ead_proxy", "sum"),
        actual_reserve=("actual_reserve", "sum"),
        calculated_reserve_with_collateral=("calculated_reserve_with_collateral", "sum"),
        el_model=("el_model", "sum"),
        KRV_base=("rwa_commitment", "sum"),
        code_8770=("risk_addon_amount", "sum"),
        rwa_credit_base=("rwa_credit", "sum"),
        rwa_commitment_base=("rwa_commitment", "sum"),
        risk_addon_amount_base=("risk_addon_amount", "sum"),
    ).reset_index()

    extra = []
    for bank_id, g in loans_calc.groupby("bank_id"):
        extra.append({
            "bank_id": bank_id,
            "ARcorp": g.loc[g["borrower_size"].ne("MSP"), "rwa_credit"].sum(),
            "ARMSP": g.loc[g["borrower_size"].eq("MSP"), "rwa_credit"].sum(),
            "transport_ead": g.loc[g["sector"].eq("transport"), "ead_proxy"].sum(),
            "problem_ead": g.loc[g["quality_category"].isin(["IV", "V"]), "ead_proxy"].sum(),
        })

    out = banks.merge(agg, on="bank_id", how="left").merge(pd.DataFrame(extra), on="bank_id", how="left")
    out = out.fillna(0)

    out["ARB"] = 0.03 * out["assets_total"]
    out["ARpr"] = out["other_assets"] * 0.75
    out["code_8783"] = out["code_8770"] * 0.50
    out["PK"] = out["problem_ead"] * 0.05

    out["AR_total"] = out["ARB"] + out["ARcorp"] + out["ARMSP"] + out["ARpr"]

    denominator = (
        out["AR_total"]
        + out["code_8770"]
        + out["code_8783"]
        + out["KRV_base"]
        + 12.5 * out["operational_risk_OR"]
        + out["market_risk_RR"]
        + out["PK"]
    )

    out["denominator_1"] = denominator
    out["denominator_2"] = denominator
    out["denominator_0"] = denominator

    out["K0_total_capital_before"] = out["denominator_0"] * out["target_n1_0_before"] / 100
    out["K1_base_capital_before"] = out["K0_total_capital_before"] * out["k1_share_of_k0"]
    out["K2_core_capital_before"] = out["K0_total_capital_before"] * out["k2_share_of_k0"]

    out["N1_1_before"] = out["K1_base_capital_before"] / out["denominator_1"] * 100
    out["N1_2_before"] = out["K2_core_capital_before"] / out["denominator_2"] * 100
    out["N1_0_before"] = out["K0_total_capital_before"] / out["denominator_0"] * 100

    out["denominator_n1_1_before"] = out["denominator_1"]
    out["denominator_n1_2_before"] = out["denominator_2"]
    out["denominator_n1_0_before"] = out["denominator_0"]

    return out
