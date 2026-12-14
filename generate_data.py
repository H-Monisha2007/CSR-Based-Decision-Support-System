"""
Synthetic Data Generator for ImpactLens AI — CSR Portfolio Optimizer.
Creates projects.csv, regional_need.csv, and csr_funding.csv for hackathon prototyping.
"""

import os
import random
import pandas as pd
import numpy as np

# Set reproducible random seed
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

DISCLAIMER = "# Synthetic demo data created for hackathon prototyping.\n"

DISTRICTS_TN = [
    "Ariyalur", "Chengalpattu", "Chennai", "Coimbatore", "Cuddalore",
    "Dharmapuri", "Dindigul", "Erode", "Kallakurichi", "Kanchipuram",
    "Kanyakumari", "Karur", "Krishnagiri", "Madurai", "Mayiladuthurai",
    "Nagapattinam", "Namakkal", "Nilgiris", "Perambalur", "Pudukkottai",
    "Ramanathapuram", "Ranipet", "Salem", "Sivaganga", "Tenkasi",
    "Thanjavur", "Theni", "Thoothukudi", "Tiruchirappalli", "Tirunelveli",
    "Tirupathur", "Tiruppur", "Tiruvallur", "Tiruvannamalai", "Tiruvarur",
    "Vellore", "Viluppuram", "Virudhunagar"
]

SECTORS = [
    "Education", "Healthcare", "Clean Water", "Environment",
    "Women Empowerment", "Rural Development", "Skill Development"
]

REGION_TYPES = ["Rural", "Urban", "Semi-Urban"]
EVIDENCE_QUALITIES = ["High", "Medium", "Low"]
EXECUTION_RISKS = ["Low", "Medium", "High"]

NGO_PREFIXES = ["Asha", "Gramin", "Vriksha", "Margadarshi", "Seva", "Jan", "Utthan", "Samriddhi", "Kalam", "Navodaya", "Deepam", "Shakti", "Vidyoday", "Green", "Aarogya"]
NGO_SUFFIXES = ["Foundation", "Trust", "Society", "Initiatives", "Welfare Association", "Sansthan", "Council", "Network"]

def generate_ngo_names(count=20):
    ngos = set()
    while len(ngos) < count:
        prefix = random.choice(NGO_PREFIXES)
        suffix = random.choice(NGO_SUFFIXES)
        name = f"{prefix} {suffix}"
        ngos.add(name)
    return list(ngos)

NGOS = generate_ngo_names(25)

# ---------------------------------------------------------
# DATASET 2 & 3 GENERATION: Regional Need & Existing CSR Funding
# ---------------------------------------------------------
def generate_regional_data():
    regional_need_rows = []
    csr_funding_rows = []
    
    # We will pick 15 key Tamil Nadu districts representing diverse profiles
    selected_districts = [
        # High Need + Low Funding
        ("Dharmapuri", 85, 80, 75, 90, 70, 1500000, 2),
        ("Ramanathapuram", 88, 85, 70, 85, 80, 1200000, 1),
        ("Viluppuram", 82, 75, 80, 70, 85, 2000000, 3),
        
        # High Need + High Funding (Well-targeted CSR hotspot)
        ("Tiruvannamalai", 80, 78, 72, 75, 78, 12500000, 14),
        ("Pudukkottai", 78, 70, 75, 80, 72, 9800000, 11),
        
        # Low Need + High Funding (Saturated Urban/Industrial Hubs)
        ("Chennai", 20, 15, 10, 15, 25, 45000000, 48),
        ("Coimbatore", 25, 20, 18, 20, 22, 38000000, 35),
        ("Chengalpattu", 30, 25, 22, 28, 30, 28000000, 26),
        
        # Medium Need + Medium Funding
        ("Madurai", 55, 50, 48, 52, 58, 14000000, 15),
        ("Tiruchirappalli", 50, 45, 42, 40, 50, 16500000, 18),
        ("Salem", 58, 52, 50, 55, 60, 13200000, 13),
        
        # Additional Mix
        ("Nilgiris", 65, 70, 60, 65, 55, 4500000, 5),
        ("Cuddalore", 68, 62, 58, 60, 64, 8500000, 8),
        ("Nagapattinam", 72, 68, 65, 75, 70, 3800000, 4),
        ("Thiruvarur", 70, 65, 60, 68, 66, 3200000, 3),
    ]
    
    for dist, pov, hc, edu, wat, emp, funding, p_count in selected_districts:
        # Documented formula for overall_need_score:
        # Weighted combination: Poverty (30%), Healthcare (20%), Education (20%), Water (15%), Employment (15%)
        overall = round(0.30 * pov + 0.20 * hc + 0.20 * edu + 0.15 * wat + 0.15 * emp, 2)
        
        regional_need_rows.append({
            "state": "Tamil Nadu",
            "district": dist,
            "poverty_score": pov,
            "healthcare_gap": hc,
            "education_gap": edu,
            "water_gap": wat,
            "employment_gap": emp,
            "overall_need_score": overall
        })
        
        csr_funding_rows.append({
            "state": "Tamil Nadu",
            "district": dist,
            "existing_csr_funding": funding, # INR
            "number_of_projects": p_count
        })
        
    df_need = pd.DataFrame(regional_need_rows)
    df_funding = pd.DataFrame(csr_funding_rows)
    
    return df_need, df_funding, [d[0] for d in selected_districts]

# ---------------------------------------------------------
# DATASET 1 GENERATION: Projects (with Trade-Off Profiles)
# ---------------------------------------------------------
def generate_projects_data(districts):
    project_templates = [
        # (Sector, Name, Description, RegionType, CostRange, BeneficiaryRange, Evidence, Risk, ExperienceRange)
        ("Education", "Smart Digital Classroom Program", "Equipping rural government schools with digital teaching tools and interactive media.", "Rural", (800000, 2500000), (5000, 25000), "High", "Low", (5, 15)),
        ("Education", "Girl Child Tribal Literacy Drive", "Community-based literacy centers for tribal girls in remote hilly regions.", "Rural", (500000, 1500000), (1200, 4000), "Medium", "Medium", (3, 8)),
        ("Healthcare", "Mobile Maternal Health Clinics", "Deploying van-based health diagnostic units for pregnant women in rural belts.", "Rural", (2000000, 6000000), (8000, 30000), "High", "Medium", (6, 12)),
        ("Healthcare", "Urban Slum Dialysis Care Initiative", "Providing free dialysis care subsidies to low-income urban patients.", "Urban", (3500000, 8000000), (1000, 3500), "High", "Low", (8, 20)),
        ("Clean Water", "Solar Community RO Water Plants", "Installing 10,000 LPH solar-powered RO water filtration units in fluoride-affected villages.", "Rural", (1500000, 4500000), (15000, 50000), "High", "Low", (4, 10)),
        ("Clean Water", "Rainwater Harvesting in Schools", "Roof-water collection structures across government school complexes.", "Semi-Urban", (400000, 1200000), (3000, 10000), "Medium", "Low", (2, 6)),
        ("Environment", "Coastal Mangrove Restoration", "Reforestation of degraded coastal mangrove belts to mitigate storm surges.", "Rural", (2500000, 7000000), (25000, 100000), "Medium", "High", (4, 12)),
        ("Environment", "Urban Mini-Forest Creation (Miyawaki)", "Dense urban forestry program on public vacant plots.", "Urban", (1000000, 3000000), (10000, 40000), "Low", "Medium", (1, 5)),
        ("Women Empowerment", "Micro-Enterprise Dairy Cooperative", "Providing crossbred cows and milk storage infrastructure to women self-help groups.", "Rural", (1800000, 5000000), (500, 2000), "High", "Medium", (5, 14)),
        ("Women Empowerment", "Textile & Garment Skill Center", "Establishing stitching and apparel production hubs for rural women.", "Semi-Urban", (1200000, 3500000), (800, 2500), "Medium", "Low", (3, 9)),
        ("Skill Development", "AI & Robotics Vocational Lab", "Advanced computer labs and coding bootcamp for ITI students.", "Urban", (2800000, 6500000), (600, 1800), "High", "Low", (6, 15)),
        ("Skill Development", "Green Energy Technician Course", "Training youth in solar panel installation and EV battery maintenance.", "Semi-Urban", (1500000, 4000000), (1000, 3000), "Medium", "Medium", (2, 7)),
        ("Rural Development", "Agri-Solar Irrigation Pumps", "Providing subsidized solar pump sets to small and marginal farmers.", "Rural", (3000000, 8500000), (400, 1500), "High", "Low", (7, 18)),
        ("Rural Development", "Village Bio-Gas & Sanitation Project", "Constructing community biogas units fed by livestock waste.", "Rural", (1000000, 2800000), (2000, 6000), "Low", "High", (2, 6)),
    ]

    projects = []
    
    # We generate 35 distinct project records
    for i in range(1, 36):
        tmpl = random.choice(project_templates)
        sector, base_name, desc, region_type, cost_rng, ben_rng, ev_qual, risk, exp_rng = tmpl
        
        district = random.choice(districts)
        ngo = random.choice(NGOS)
        
        cost = random.randint(cost_rng[0] // 10000, cost_rng[1] // 10000) * 10000
        beneficiaries = random.randint(ben_rng[0] // 50, ben_rng[1] // 50) * 50
        duration = random.choice([6, 12, 18, 24, 36])
        exp_years = random.randint(exp_rng[0], exp_rng[1])
        
        # Inject specific trade-off profiles for realistic optimization challenges
        if i % 7 == 0:
            # Profile A: Very high beneficiaries, low evidence quality (Mass reach, risky evidence)
            beneficiaries = beneficiaries * 3
            ev_qual = "Low"
            risk = "High"
        elif i % 7 == 1:
            # Profile B: High cost, high evidence, high need rural district (Gold standard, expensive)
            district = random.choice(["Dharmapuri", "Ramanathapuram", "Viluppuram"])
            cost = cost * 2
            ev_qual = "High"
            risk = "Low"
            region_type = "Rural"
        elif i % 7 == 2:
            # Profile C: Excellent cost efficiency, but in heavily funded saturated district (Chennai/Coimbatore)
            district = random.choice(["Chennai", "Coimbatore"])
            cost = cost // 2
            beneficiaries = beneficiaries * 2
            ev_qual = "High"
            region_type = "Urban"
        elif i % 7 == 3:
            # Profile D: Low cost, high execution risk, new NGO (Emerging innovation)
            exp_years = random.randint(1, 2)
            risk = "High"
            ev_qual = "Medium"
            
        project_name = f"{base_name} - {district}"
        
        projects.append({
            "project_id": f"PRJ-{i:03d}",
            "project_name": project_name,
            "ngo_name": ngo,
            "sector": sector,
            "state": "Tamil Nadu",
            "district": district,
            "block_village": f"{district} Central Block",
            "verification_status": "VERIFIED" if i % 2 == 0 else ("PARTIALLY VERIFIED" if i % 3 == 0 else "UNVERIFIED"),
            "region_type": region_type,
            "requested_budget": cost,
            "expected_beneficiaries": beneficiaries,
            "duration_months": duration,
            "project_description": f"{desc} Implemented in {district} district.",
            "evidence_quality": ev_qual,
            "execution_risk": risk,
            "ngo_experience_years": exp_years
        })
        
    return pd.DataFrame(projects)

# ---------------------------------------------------------
# MAIN EXECUTION & VALIDATION
# ---------------------------------------------------------
def main():
    print("Generating synthetic demo datasets for ImpactLens AI...")
    
    df_need, df_funding, districts = generate_regional_data()
    df_projects = generate_projects_data(districts)
    
    # Paths
    projects_csv = os.path.join(DATA_DIR, "projects.csv")
    need_csv = os.path.join(DATA_DIR, "regional_need.csv")
    funding_csv = os.path.join(DATA_DIR, "csr_funding.csv")
    
    # Save CSVs
    df_projects.to_csv(projects_csv, index=False)
    df_need.to_csv(need_csv, index=False)
    df_funding.to_csv(funding_csv, index=False)
    
    print("\n=================================================")
    print("DATASET VALIDATION CHECKS")
    print("=================================================")
    
    for name, df in [("projects.csv", df_projects), ("regional_need.csv", df_need), ("csr_funding.csv", df_funding)]:
        print(f"\n--- Checking {name} ---")
        print(f"Shape: {df.shape}")
        print(f"Missing Values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
        print(f"Duplicate Rows: {df.duplicated().sum()}")
        
    # Categorical & Numerical assertions
    assert df_projects["requested_budget"].min() > 0, "Negative or zero budget found!"
    assert df_projects["expected_beneficiaries"].min() > 0, "Negative or zero beneficiaries found!"
    assert set(df_projects["region_type"]).issubset(set(REGION_TYPES)), "Invalid region_type found!"
    assert set(df_projects["evidence_quality"]).issubset(set(EVIDENCE_QUALITIES)), "Invalid evidence_quality found!"
    assert set(df_projects["execution_risk"]).issubset(set(EXECUTION_RISKS)), "Invalid execution_risk found!"
    
    # Match districts
    proj_districts = set(df_projects["district"])
    need_districts = set(df_need["district"])
    funding_districts = set(df_funding["district"])
    
    assert proj_districts.issubset(need_districts), "Project districts not matching regional_need!"
    assert need_districts == funding_districts, "Need and Funding districts mismatch!"
    
    print("\n[PASSED] All validation checks PASSED successfully!")
    print("\nDataset Generation Summary:")
    print(f"- Total Projects: {len(df_projects)}")
    print(f"- Total Districts Covered: {len(df_need)}")
    print(f"- Total Budget Requested (All Projects): INR {df_projects['requested_budget'].sum():,.2f}")
    print(f"- Total Beneficiaries Targeted: {df_projects['expected_beneficiaries'].sum():,}")

if __name__ == "__main__":
    main()
