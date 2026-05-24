import numpy as np
import pandas as pd

from .utils import clip_series, choose_from_config_mix


def build_synthetic_banks(cfg):
    banks = cfg["bank_profiles"].copy()

    banks["assets_total"] = banks["assets_total_bn"] * 1e9
    banks["other_assets"] = banks["assets_total"] * banks["other_assets_share"]
    banks["loan_portfolio_target"] = banks["assets_total"] - banks["other_assets"]
    banks["operational_risk_OR"] = banks["assets_total"] * banks["operational_risk_to_assets"]
    banks["market_risk_RR"] = banks["assets_total"] * banks["market_risk_to_assets"]

    return banks


def assign_banks_to_clients(pd_output, banks, rng):
    df = pd_output.copy()

    bank_ids = banks["bank_id"].tolist()
    bank_profiles = banks.set_index("bank_id")["bank_profile"].to_dict()

    assigned = []
    for _, row in df.iterrows():
        rb = int(row["risk_bucket"])

        if rb <= 3:
            probs = np.array([0.34, 0.16, 0.22, 0.12, 0.16])
        elif rb <= 6:
            probs = np.array([0.22, 0.22, 0.22, 0.18, 0.16])
        elif rb <= 8:
            probs = np.array([0.12, 0.28, 0.20, 0.23, 0.17])
        else:
            probs = np.array([0.07, 0.30, 0.16, 0.27, 0.20])

        assigned.append(rng.choice(bank_ids, p=probs / probs.sum()))

    df["bank_id"] = assigned
    df["bank_profile"] = df["bank_id"].map(bank_profiles)
    return df


def build_borrowers(pd_output_with_bank, cfg, rng):
    df = pd_output_with_bank.copy()
    n = len(df)

    sectors = [
        choose_from_config_mix(cfg["bank_sector_mix"], "bank_profile", profile, "sector", "probability", rng)
        for profile in df["bank_profile"].values
    ]

    borrowers = pd.DataFrame({
        "borrower_id": df["client_id"].values,
        "bank_id": df["bank_id"].values,
        "borrower_name": [f"Borrower_{i:07d}" for i in range(1, n + 1)],
        "sector": sectors,
    })

    okved_map = cfg["sector_okved_mapping"].set_index("sector")["okved_section"].to_dict()
    borrowers["okved_section"] = borrowers["sector"].map(okved_map)

    risk_bucket = df["risk_bucket"].values
    base_age = rng.gamma(shape=4.0, scale=3.0, size=n)
    risk_age_penalty = (risk_bucket - 1) * rng.uniform(0.15, 0.45, size=n)

    borrowers["company_age_years"] = clip_series(base_age - risk_age_penalty, 0.5, 35).round(1)

    msp_prob = np.select(
        [
            borrowers["sector"].eq("trade"),
            borrowers["sector"].eq("other"),
            borrowers["sector"].eq("transport"),
            borrowers["sector"].eq("construction"),
            borrowers["sector"].eq("manufacturing"),
        ],
        [0.70, 0.65, 0.45, 0.35, 0.40],
        default=0.50,
    )

    borrowers["borrower_size"] = np.where(rng.binomial(1, msp_prob) == 1, "MSP", "Corporate")
    return borrowers


def build_contracts(pd_output_with_bank, borrowers, cfg, rng):
    df = pd_output_with_bank[["client_id", "bank_id", "pd_calibrated", "target_default", "risk_bucket", "risk_segment"]].copy()
    df = df.rename(columns={"client_id": "borrower_id"})
    df = df.merge(borrowers[["borrower_id", "sector", "borrower_size"]], on="borrower_id", how="left")

    n = len(df)
    df["loan_id"] = [f"LN_{i:08d}" for i in range(1, n + 1)]

    df["loan_type"] = [
        choose_from_config_mix(cfg["product_mix_by_sector"], "sector", sector, "loan_type", "probability", rng)
        for sector in df["sector"].values
    ]

    purpose_map = cfg["loan_purpose_mapping"].set_index("loan_type")["loan_purpose"].to_dict()
    df["loan_purpose"] = df["loan_type"].map(purpose_map)

    params = cfg["product_amount_params"].set_index("loan_type").to_dict("index")
    amounts = []

    for _, row in df.iterrows():
        p = params[row["loan_type"]]
        amount = rng.lognormal(mean=p["lognormal_mu"], sigma=p["lognormal_sigma"])

        if row["borrower_size"] == "Corporate":
            amount *= rng.uniform(1.7, 3.8)
        else:
            amount *= rng.uniform(0.45, 1.15)

        if row["sector"] == "transport":
            amount *= rng.uniform(1.10, 1.45)

        amounts.append(amount)

    df["contract_amount"] = np.round(clip_series(np.asarray(amounts), 1_000_000, 2_500_000_000), -3)
    df["term_months"] = rng.integers(6, 96, size=n)
    df["interest_rate_current"] = clip_series(0.155 + df["pd_calibrated"].values * 0.45 + rng.normal(0, 0.012, size=n), 0.055, 0.38)

    p_restruct = clip_series(0.02 + 0.45 * df["pd_calibrated"].values + 0.15 * df["target_default"].values, 0.0, 0.70)
    has_restruct = rng.binomial(1, p_restruct)
    df["restructuring_count"] = np.where(has_restruct == 1, rng.integers(1, 4, size=n), 0)

    p_bankruptcy = clip_series(0.002 + 0.18 * df["pd_calibrated"].values + 0.12 * df["target_default"].values, 0.0, 0.45)
    df["bankruptcy_flag"] = rng.binomial(1, p_bankruptcy)

    return df


def build_collateral(contracts, cfg, rng):
    df = contracts[["loan_id", "loan_type", "contract_amount", "risk_bucket"]].copy()
    n = len(df)

    df["collateral_kind"] = [
        choose_from_config_mix(cfg["collateral_mix_by_product"], "loan_type", product, "collateral_kind", "probability", rng)
        for product in df["loan_type"].values
    ]

    params = cfg["collateral_params"].set_index("collateral_kind").to_dict("index")

    coverage_base = df["collateral_kind"].map(lambda x: params[x]["coverage_base"]).astype(float).values
    haircut = df["collateral_kind"].map(lambda x: params[x]["haircut"]).astype(float).values
    risk_penalty = (df["risk_bucket"].values - 1) * 0.025

    coverage_ratio = clip_series(coverage_base - risk_penalty + rng.normal(0, 0.12, size=n), 0.0, 1.50)

    df["collateral_value_rub"] = np.round(df["contract_amount"].values * coverage_ratio, -3)
    df["accepted_collateral_value_principal"] = np.round(df["collateral_value_rub"].values * (1 - haircut), -3)

    return df[["loan_id", "collateral_kind", "collateral_value_rub", "accepted_collateral_value_principal"]]


def assign_quality_category(pd_values, target_default, restructuring_count, bankruptcy_flag, overdue_share):
    pd_values = np.asarray(pd_values, dtype=float)
    target_default = np.asarray(target_default, dtype=int)
    restructuring_count = np.asarray(restructuring_count, dtype=float)
    bankruptcy_flag = np.asarray(bankruptcy_flag, dtype=int)
    overdue_share = np.asarray(overdue_share, dtype=float)

    category = np.full(len(pd_values), "I", dtype=object)

    category[(pd_values >= 0.015) | (overdue_share > 0.00)] = "II"
    category[(pd_values >= 0.035) | (overdue_share >= 0.05) | (restructuring_count > 0)] = "III"
    category[(pd_values >= 0.080) | (overdue_share >= 0.20) | (restructuring_count >= 2)] = "IV"
    category[(target_default == 1) | (bankruptcy_flag == 1) | (pd_values >= 0.180) | (overdue_share >= 0.50)] = "V"

    return category


def build_debt_and_service(contracts, collateral, cfg, rng):
    df = contracts.merge(collateral, on="loan_id", how="left")
    n = len(df)

    base_outstanding_ratio = clip_series(0.65 + rng.normal(0, 0.15, size=n) + df["pd_calibrated"].values * 0.18, 0.05, 1.15)
    total_principal_debt = np.round(df["contract_amount"].values * base_outstanding_ratio, -3)

    p_has_overdue = clip_series(0.03 + 0.95 * df["pd_calibrated"].values + 0.30 * df["target_default"].values, 0.0, 0.95)
    has_overdue = rng.binomial(1, p_has_overdue)

    overdue_share = np.where(
        has_overdue == 1,
        clip_series(rng.beta(1.2, 6.0, size=n) + df["pd_calibrated"].values * 0.55 + df["target_default"].values * 0.25, 0.01, 0.85),
        0.0,
    )

    principal_overdue = np.round(total_principal_debt * overdue_share, -3)
    principal_current = np.round(total_principal_debt - principal_overdue, -3)

    quality_category = assign_quality_category(
        df["pd_calibrated"].values,
        df["target_default"].values,
        df["restructuring_count"].values,
        df["bankruptcy_flag"].values,
        overdue_share,
    )

    reserve_params = cfg["reserve_rates"].set_index("quality_category").to_dict("index")
    reserve_rate = np.array([reserve_params[c]["reserve_rate"] for c in quality_category])
    reserve_floor_rate = np.array([reserve_params[c]["reserve_floor_rate"] for c in quality_category])

    ead_proxy = principal_current + principal_overdue
    accepted_collateral = df["accepted_collateral_value_principal"].fillna(0).values

    uncovered_reserve = np.maximum(ead_proxy - accepted_collateral, 0) * reserve_rate
    floor_reserve = ead_proxy * reserve_floor_rate
    calculated_reserve_with_collateral = np.round(np.maximum(uncovered_reserve, floor_reserve), -3)
    actual_reserve = np.round(calculated_reserve_with_collateral * rng.uniform(0.92, 1.08, size=n), -3)

    debt = pd.DataFrame({
        "loan_id": df["loan_id"].values,
        "bank_id": df["bank_id"].values,
        "borrower_id": df["borrower_id"].values,
        "sector": df["sector"].values,
        "borrower_size": df["borrower_size"].values,
        "pd_calibrated": df["pd_calibrated"].values,
        "target_default": df["target_default"].values,
        "principal_current": principal_current,
        "principal_overdue": principal_overdue,
        "ead_proxy": ead_proxy,
        "quality_category": quality_category,
        "reserve_rate": reserve_rate,
        "reserve_floor_rate": reserve_floor_rate,
        "calculated_reserve_with_collateral": calculated_reserve_with_collateral,
        "actual_reserve": actual_reserve,
        "debt_service_quality": np.select(
            [overdue_share == 0, overdue_share <= 0.05, overdue_share <= 0.20, overdue_share > 0.20],
            ["good", "medium", "weak", "bad"],
            default="medium",
        ),
    })

    monthly_rate = df["interest_rate_current"].values / 12

    interest_claims = pd.DataFrame({
        "loan_id": df["loan_id"].values,
        "interest_claims_current": np.round(principal_current * monthly_rate * rng.uniform(0.7, 1.3, size=n), -2),
        "interest_claims_overdue": np.round(principal_overdue * monthly_rate * rng.uniform(0.8, 2.0, size=n), -2),
    })

    has_commitment = rng.binomial(1, np.where(df["loan_type"].isin(["credit_line", "working_capital"]), 0.65, 0.18))
    undrawn_limit = np.round(has_commitment * df["contract_amount"].values * rng.uniform(0.05, 0.55, size=n), -3)
    credit_conversion_factor = np.where(undrawn_limit > 0, rng.choice([0.2, 0.5, 1.0], size=n, p=[0.45, 0.40, 0.15]), 0.0)

    commitments = pd.DataFrame({
        "loan_id": df["loan_id"].values,
        "undrawn_limit": undrawn_limit,
        "credit_conversion_factor": credit_conversion_factor,
        "commitment_credit_equivalent": np.round(undrawn_limit * credit_conversion_factor, -3),
    })

    service = pd.DataFrame({
        "loan_id": df["loan_id"].values,
        "principal_payment_frequency": "monthly",
        "interest_payment_frequency": "monthly",
    })

    return debt, interest_claims, commitments, service


def build_all_synthetic_sources(pd_output, cfg, rng):
    banks = build_synthetic_banks(cfg)
    pd_output_with_bank = assign_banks_to_clients(pd_output, banks, rng)
    borrowers = build_borrowers(pd_output_with_bank, cfg, rng)
    contracts = build_contracts(pd_output_with_bank, borrowers, cfg, rng)
    collateral = build_collateral(contracts, cfg, rng)
    debt, interest_claims, commitments, service = build_debt_and_service(contracts, collateral, cfg, rng)

    return {
        "banks": banks,
        "pd_output_with_bank": pd_output_with_bank,
        "borrowers": borrowers,
        "contracts": contracts,
        "collateral": collateral,
        "debt": debt,
        "interest_claims": interest_claims,
        "commitments": commitments,
        "service": service,
    }
