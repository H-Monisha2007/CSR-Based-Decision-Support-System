"""
Synthetic Historical Data Generator for ImpactLens AI — CSR Portfolio Optimizer.
Generates historical_csr_projects.csv for ML model training and evaluation.

DISCLAIMER:
The included historical CSR dataset is synthetic demonstration data created for the prototype.
It must be replaced with real historical CSR outcome data for production deployment.
"""

import os
import random
import pandas as pd
import numpy as np

# Set fixed random seed for 100% reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

DISCLAIMER_COMMENT = (
    "# The included historical CSR dataset is synthetic demonstration data created for the prototype. "
    "It must be replaced with real historical CSR outcome data for production deployment.\n"
)

DISTRICTS = [
    "Dharmapuri", "Ramanathapuram", "Viluppuram", "Tiruvannamalai", "Pudukkottai",
    "Chennai", "Coimbatore", "Chengalpattu", "Madurai", "Tiruchirappalli",
    "Salem", "Nilgiris", "Cuddalore", "Nagapattinam", "Thiruvarur"
]

SECTORS = [
    "Education", "Healthcare", "Clean Water", "Environment",
    "Women Empowerment", "Rural Development", "Skill Development"
]

REGION_TYPES = ["Rural", "Urban", "Semi-Urban"]
EVIDENCE_QUALITIES = ["High", "Medium", "Low"]
EXECUTION_RISKS = ["Low", "Medium", "High"]

NGO_PREFIXES = [
    "Asha", "Gramin", "Vriksha", "Margadarshi", "Seva", "Jan", "Utthan",
    "Samriddhi", "Kalam", "Navodaya", "Deepam", "Shakti", "Vidyoday", "Green", "Aarogya"
]
NGO_SUFFIXES = ["Foundation", "Trust", "Society", "Initiatives", "Welfare Association", "Sansthan", "Council", "Network"]

DISTRICT_NEED_BASE = {
    "Dharmapuri": 85, "Ramanathapuram": 88, "Viluppuram": 82, "Tiruvannamalai": 80,
    "Pudukkottai": 78, "Chennai": 20, "Coimbatore": 25, "Chengalpattu": 30,
    "Madurai": 55, "Tiruchirappalli": 50, "Salem": 58, "Nilgiris": 65,
    "Cuddalore": 68, "Nagapattinam": 72, "Thiruvarur": 70
}

DISTRICT_FUNDING_BASE = {
    "Dharmapuri": 1500000, "Ramanathapuram": 1200000, "Viluppuram": 2000000, "Tiruvannamalai": 12500000,
    "Pudukkottai": 9800000, "Chennai": 45000000, "Coimbatore": 38000000, "Chengalpattu": 28000000,
    "Madurai": 14000000, "Tiruchirappalli": 16500000, "Salem": 13200000, "Nilgiris": 4500000,
    "Cuddalore": 8500000, "Nagapattinam": 3800000, "Thiruvarur": 3200000
}


def generate_ngos(count=50):
    ngos = []
    for i in range(count):
        prefix = random.choice(NGO_PREFIXES)
        suffix = random.choice(NGO_SUFFIXES)
        name = f"{prefix} {suffix} #{i+1}"
        exp_years = random.randint(1, 25)
        success_rate = round(random.uniform(0.55, 0.98), 2)
        ngos.append({
            "ngo_name": name,
            "ngo_experience_years": exp_years,
            "past_ngo_success_rate": success_rate
        })
    return ngos


def generate_historical_dataset(num_records=3000):
    ngos = generate_ngos(60)
    rows = []

    for i in range(1, num_records + 1):
        ngo = random.choice(ngos)
        sector = random.choice(SECTORS)
        district = random.choice(DISTRICTS)
        region_type = random.choice(REGION_TYPES)
        evidence_quality = random.choice(EVIDENCE_QUALITIES)
        execution_risk = random.choice(EXECUTION_RISKS)
        duration_months = random.choice([6, 12, 18, 24, 36])

        # Requested Budget (2 Lakhs to 1 Crore)
        requested_budget = round(random.uniform(200000, 10000000), -4)

        # Expected Beneficiaries (100 to 45,000)
        beneficiaries = int(np.random.lognormal(mean=7.5, sigma=0.9))
        beneficiaries = int(np.clip(beneficiaries, 100, 50000))

        # Regional need & funding
        base_need = DISTRICT_NEED_BASE[district]
        need_score = round(np.clip(base_need + np.random.normal(0, 5), 10, 95), 1)

        base_funding = DISTRICT_FUNDING_BASE[district]
        existing_csr_funding = round(max(500000, base_funding + np.random.normal(0, base_funding * 0.15)), -4)

        ngo_exp = ngo["ngo_experience_years"]
        past_success = ngo["past_ngo_success_rate"]

        # Post-project outcome measurements (kept in historical dataset for record keeping)
        # Note: These outcome metrics correlate with real performance, but MUST NOT be used in prediction model features X.
        budget_utilization = round(np.clip(np.random.normal(0.92, 0.08), 0.60, 1.10), 2)
        completion_rate = round(np.clip(past_success + np.random.normal(0.02, 0.06), 0.60, 1.00), 2)
        beneficiary_reach_rate = round(np.clip(np.random.normal(0.95, 0.12), 0.50, 1.35), 2)

        # -------------------------------------------------------------
        # SYNTHETIC TARGET GENERATION (impact_score: 0-100)
        # Incorporating non-linear terms, interactions, diminishing returns, risk & experience effects, and noise.
        # -------------------------------------------------------------
        # 1. Need Severity component (0 to 25 points)
        ns_comp = 0.25 * need_score

        # 2. Beneficiary Reach & Cost Efficiency component (diminishing returns via log, 0 to 18 points)
        ben_per_lakh = beneficiaries / (requested_budget / 100000.0)
        cost_eff_comp = 4.5 * np.log1p(ben_per_lakh)

        # 3. NGO Experience & Past Track Record (0 to 18 points)
        ngo_comp = (past_success * 12.0) + (0.3 * min(ngo_exp, 15))

        # 4. Evidence Quality bonus (1 to 8 points)
        ev_map = {"High": 8.0, "Medium": 4.0, "Low": 1.0}
        ev_comp = ev_map[evidence_quality]

        # 5. Execution Risk penalty & Experience Interaction (-10 to 6 points)
        risk_map = {"Low": 6.0, "Medium": 2.0, "High": -6.0}
        risk_comp = risk_map[execution_risk]
        if execution_risk == "High" and ngo_exp < 4:
            risk_comp -= 5.0  # High risk + low experience penalty interaction

        # 6. Need-Funding Gap bonus (0 to 8 points)
        funding_gap_ratio = need_score / (np.log1p(existing_csr_funding / 100000.0) + 1.0)
        gap_comp = 2.0 * np.clip(funding_gap_ratio, 0, 4)

        # 7. Sector/Region latent synergy (0 to 4 points)
        region_bonus = 4.0 if region_type == "Rural" else (2.0 if region_type == "Semi-Urban" else 0.0)

        # Base non-linear target score
        raw_target = (
            5.0
            + ns_comp
            + cost_eff_comp
            + ngo_comp
            + ev_comp
            + risk_comp
            + gap_comp
            + region_bonus
        )

        # Add moderate stochastic Gaussian noise (sigma = 4.0)
        noise = np.random.normal(0, 4.0)
        impact_score = round(float(np.clip(raw_target + noise, 5.0, 98.0)), 2)

        rows.append({
            "project_id": f"PRJ-HIST-{i:04d}",
            "project_name": f"{sector} Project - {district} #{i}",
            "ngo_name": ngo["ngo_name"],
            "sector": sector,
            "district": district,
            "region_type": region_type,
            "requested_budget": requested_budget,
            "beneficiaries": beneficiaries,
            "duration_months": duration_months,
            "need_score": need_score,
            "existing_csr_funding": existing_csr_funding,
            "ngo_experience_years": ngo_exp,
            "past_ngo_success_rate": past_success,
            "evidence_quality": evidence_quality,
            "execution_risk": execution_risk,
            # Post-project outcome fields (Historical records only; excluded from model X)
            "budget_utilization": budget_utilization,
            "completion_rate": completion_rate,
            "beneficiary_reach_rate": beneficiary_reach_rate,
            # Target variable
            "impact_score": impact_score
        })

    df = pd.DataFrame(rows)
    return df


def main():
    print("Generating synthetic historical CSR outcomes dataset (3000 records)...")
    df = generate_historical_dataset(3000)

    output_path = os.path.join(DATA_DIR, "historical_csr_projects.csv")

    # Save CSV cleanly
    df.to_csv(output_path, index=False)

    print(f"[OK] Successfully created historical dataset at: {output_path}")
    print(f"Total Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print("\nDataset Summary Statistics:")
    print(df[["requested_budget", "beneficiaries", "need_score", "impact_score"]].describe())


if __name__ == "__main__":
    main()
