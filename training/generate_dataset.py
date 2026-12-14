"""
Synthetic CSR Dataset Generator for ImpactLensMap.

IMPORTANT DISCLAIMER:
---------------------
This script generates SYNTHETIC demonstration data for prototyping purposes.
The generated data does NOT represent real-world CSR statistics, actual
government records, or confidential corporate data.

Generated Fields:
- project_id: Unique identifier
- project_name: Descriptive project name
- sector: CSR sector (Education, Healthcare, Clean Water, etc.)
- region: Geographic region category
- state: Indian state
- district: District within the state
- latitude/longitude: Approximate coordinates (synthetic)
- beneficiaries: Expected number of beneficiaries
- requested_budget: Project budget in INR
- previous_performance: Historical NGO performance score (0-1)
- implementation_feasibility: How feasible the project is (0-1)
- community_need: Regional community need score (0-1)
- organization_priority: Organizational strategic priority (0-1)
- project_risk: Risk assessment score (0-1, higher = riskier)
- existing_funding: Current funding in the region (INR)
- funding_gap: Difference between needed and existing funding (0-1)
- project_duration: Duration in months
- past_success_rate: Historical success rate for similar projects (0-1)
- social_impact_score: TARGET VARIABLE - normalized impact score (0-1)
- proposal_text: Free-text CSR proposal description

Target Variable: social_impact_score (0.0 to 1.0)

Limitations:
- Correlations are modeled with noise; real CSR dynamics are far more complex.
- Geographic coordinates are approximate centroids, not precise locations.
- Proposal text is template-based, not from real CSR submissions.
"""

import os
import sys
import scipy.stats
import random
import numpy as np
import pandas as pd

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Constants ──
SECTORS = [
    "Education", "Healthcare", "Clean Water", "Environment",
    "Women Empowerment", "Rural Development", "Skill Development",
]

STATES_DISTRICTS = {
    "Tamil Nadu": {
        "districts": ["Chennai", "Coimbatore", "Madurai", "Tiruchirappalli", "Salem",
                       "Dharmapuri", "Erode", "Tirunelveli", "Vellore", "Thanjavur",
                       "Nagapattinam", "Ramanathapuram", "Viluppuram", "Cuddalore", "Nilgiris"],
        "lat_range": (8.0, 13.5), "lon_range": (76.0, 80.5),
    },
    "Karnataka": {
        "districts": ["Bengaluru", "Mysuru", "Hubli-Dharwad", "Mangaluru", "Belagavi",
                       "Kalaburagi", "Raichur", "Bellary", "Tumkur", "Shimoga"],
        "lat_range": (11.5, 18.5), "lon_range": (74.0, 78.5),
    },
    "Maharashtra": {
        "districts": ["Mumbai", "Pune", "Nagpur", "Nashik", "Aurangabad",
                       "Kolhapur", "Solapur", "Amravati", "Latur", "Nanded"],
        "lat_range": (15.5, 22.0), "lon_range": (72.5, 80.5),
    },
    "Rajasthan": {
        "districts": ["Jaipur", "Jodhpur", "Udaipur", "Ajmer", "Kota",
                       "Bikaner", "Alwar", "Bharatpur", "Jaisalmer", "Barmer"],
        "lat_range": (23.0, 30.0), "lon_range": (69.5, 78.0),
    },
    "Uttar Pradesh": {
        "districts": ["Lucknow", "Varanasi", "Agra", "Kanpur", "Prayagraj",
                       "Gorakhpur", "Meerut", "Bareilly", "Jhansi", "Mathura"],
        "lat_range": (23.5, 30.5), "lon_range": (77.0, 84.5),
    },
    "Kerala": {
        "districts": ["Thiruvananthapuram", "Kochi", "Kozhikode", "Thrissur", "Kollam",
                       "Palakkad", "Alappuzha", "Kannur", "Malappuram", "Idukki"],
        "lat_range": (8.2, 12.8), "lon_range": (74.8, 77.5),
    },
    "Madhya Pradesh": {
        "districts": ["Bhopal", "Indore", "Jabalpur", "Gwalior", "Ujjain",
                       "Sagar", "Rewa", "Satna", "Chhindwara", "Balaghat"],
        "lat_range": (21.0, 26.5), "lon_range": (74.0, 82.5),
    },
    "Odisha": {
        "districts": ["Bhubaneswar", "Cuttack", "Puri", "Berhampur", "Sambalpur",
                       "Rourkela", "Koraput", "Kalahandi", "Mayurbhanj", "Balasore"],
        "lat_range": (17.8, 22.5), "lon_range": (81.5, 87.5),
    },
}

REGIONS = ["North", "South", "East", "West", "Central", "Northeast"]

NGO_NAMES = [
    "Asha Foundation", "Gramin Trust", "Seva Initiatives", "Shakti Welfare",
    "Navodaya Society", "Vidyoday Foundation", "Utthan Council", "Deepam Trust",
    "Green Network", "Kalam Foundation", "Margadarshi Trust", "Samriddhi Society",
    "Jan Welfare Association", "Aarogya Foundation", "Vriksha Sansthan",
    "Prayas Initiative", "Sahyog Foundation", "Unnati Trust", "Disha Society",
    "Swaraj Welfare", "Pragati Foundation", "Sankalp Trust", "Udaan Initiative",
    "Sparsh Foundation", "Jagriti Society",
]

PROJECT_TEMPLATES = {
    "Education": [
        ("Digital Classroom Initiative", "Equipping government schools with digital tablets, smart boards, and interactive educational content to improve learning outcomes for {n} students in {district}."),
        ("Girl Child STEM Program", "Establishing STEM learning centers and mentorship programs to encourage {n} girls to pursue science, technology, engineering, and mathematics education in {district}."),
        ("Adult Literacy Campaign", "Conducting comprehensive adult literacy camps and skill-building workshops for {n} illiterate adults in underserved communities of {district}."),
        ("School Infrastructure Upgrade", "Renovating school buildings, constructing new classrooms, and improving sanitation facilities for {n} students in {district} government schools."),
        ("Scholarship and Tuition Support", "Providing merit-based scholarships and free tuition support to {n} economically disadvantaged students in {district}."),
    ],
    "Healthcare": [
        ("Mobile Health Clinic", "Deploying mobile diagnostic vans with telemedicine equipment to provide primary healthcare services to {n} rural patients in {district}."),
        ("Maternal and Child Health Program", "Establishing antenatal care centers and nutrition counseling for {n} pregnant women and children under 5 in {district}."),
        ("Community Mental Health Initiative", "Training community health workers and establishing mental health helplines to serve {n} individuals in {district}."),
        ("Free Dialysis Center", "Setting up subsidized dialysis centers for {n} kidney patients from low-income families in {district}."),
        ("Vaccination and Immunization Drive", "Conducting comprehensive immunization campaigns targeting {n} children and adults in underserved areas of {district}."),
    ],
    "Clean Water": [
        ("Solar RO Water Purification Plant", "Installing solar-powered reverse osmosis water purification units serving {n} households in fluoride-affected villages of {district}."),
        ("Rainwater Harvesting System", "Constructing rooftop rainwater harvesting structures across government buildings and schools serving {n} beneficiaries in {district}."),
        ("Borewell Rehabilitation Project", "Repairing and deepening existing borewells and installing hand pumps for {n} families in water-scarce regions of {district}."),
        ("Community Water Tank Program", "Building elevated community water storage tanks with piped distribution to {n} households in {district}."),
    ],
    "Environment": [
        ("Urban Miyawaki Forest", "Creating dense urban mini-forests using the Miyawaki method on vacant public land, benefiting {n} residents of {district} with improved air quality."),
        ("Mangrove Restoration Project", "Planting and restoring coastal mangrove ecosystems to protect {n} fishing families and mitigate storm damage in {district}."),
        ("Waste Segregation and Composting", "Implementing door-to-door waste segregation, composting units, and recycling centers for {n} households in {district}."),
        ("Solar Street Lighting", "Installing solar-powered LED street lights in {n} rural villages of {district} to improve safety and reduce energy consumption."),
    ],
    "Women Empowerment": [
        ("Micro-Enterprise Dairy Cooperative", "Establishing dairy cooperatives and providing crossbred cows and cold storage to {n} women self-help groups in {district}."),
        ("Textile and Garment Skill Center", "Setting up textile manufacturing and garment stitching training centers for {n} rural women in {district}."),
        ("Women's Financial Literacy Program", "Conducting financial literacy, digital banking, and entrepreneurship workshops for {n} women in {district}."),
        ("Anti-Domestic Violence Support Network", "Creating safe houses, legal aid clinics, and counseling centers serving {n} women in {district}."),
    ],
    "Rural Development": [
        ("Farm-to-Market Road Construction", "Building all-weather farm-to-market connecting roads serving {n} farming families in remote areas of {district}."),
        ("Agri-Solar Irrigation System", "Providing subsidized solar pump sets and drip irrigation systems to {n} small and marginal farmers in {district}."),
        ("Village Digital Connectivity Hub", "Establishing digital internet kiosks and e-governance service centers in {n} villages of {district}."),
        ("Community Bio-Gas and Sanitation", "Constructing community biogas plants and individual household toilets for {n} families in {district}."),
    ],
    "Skill Development": [
        ("AI and Robotics Vocational Lab", "Creating advanced computer science labs with AI, robotics, and coding bootcamp training for {n} ITI students in {district}."),
        ("Green Energy Technician Training", "Training {n} youth in solar panel installation, EV battery maintenance, and renewable energy technology in {district}."),
        ("Agricultural Innovation Hub", "Establishing precision agriculture training centers and drone operation courses for {n} farmers in {district}."),
        ("Digital Marketing and E-commerce Training", "Conducting digital skills, e-commerce, and online marketing workshops for {n} unemployed youth in {district}."),
    ],
}


def _generate_coordinates(state_info):
    """Generate approximate lat/lon within state bounds."""
    lat = round(np.random.uniform(*state_info["lat_range"]), 4)
    lon = round(np.random.uniform(*state_info["lon_range"]), 4)
    return lat, lon


def _compute_impact_score(row):
    """
    Compute synthetic social_impact_score based on feature combinations.
    This models approximate real-world dynamics with noise.
    
    Formula:
    impact = (0.25 * community_need 
            + 0.15 * feasibility 
            + 0.15 * previous_performance 
            + 0.10 * past_success_rate
            + 0.10 * (1 - project_risk)
            + 0.10 * funding_gap
            + 0.05 * org_priority
            + 0.05 * beneficiary_factor
            + 0.05 * budget_efficiency_factor)
            + noise
    """
    # Beneficiary factor: log-normalized
    bene_factor = min(1.0, np.log1p(row["beneficiaries"]) / np.log1p(50000))
    
    # Budget efficiency: inverse of budget per beneficiary
    budget_eff = min(1.0, row["beneficiaries"] / (row["requested_budget"] / 100000 + 1))
    budget_eff = min(1.0, budget_eff / 50)  # Normalize
    
    base = (
        0.25 * row["community_need"]
        + 0.15 * row["implementation_feasibility"]
        + 0.15 * row["previous_performance"]
        + 0.10 * row["past_success_rate"]
        + 0.10 * (1.0 - row["project_risk"])
        + 0.10 * row["funding_gap"]
        + 0.05 * row["organization_priority"]
        + 0.05 * bene_factor
        + 0.05 * budget_eff
    )
    
    # Add Gaussian noise
    noise = np.random.normal(0, 0.05)
    score = np.clip(base + noise, 0.0, 1.0)
    return round(score, 4)


def generate_dataset(n_records=800):
    """Generate synthetic CSR project dataset."""
    records = []
    
    for i in range(1, n_records + 1):
        # Pick state and district
        state = random.choice(list(STATES_DISTRICTS.keys()))
        state_info = STATES_DISTRICTS[state]
        district = random.choice(state_info["districts"])
        lat, lon = _generate_coordinates(state_info)
        
        # Pick sector and template
        sector = random.choice(SECTORS)
        template_name, template_text = random.choice(PROJECT_TEMPLATES[sector])
        
        # Generate features with controlled distributions
        region = random.choice(REGIONS)
        
        # Community need: beta distribution skewed toward mid-high
        community_need = round(np.clip(np.random.beta(3, 2), 0.05, 1.0), 4)
        
        # Feasibility: generally moderate to high
        feasibility = round(np.clip(np.random.beta(4, 2), 0.1, 1.0), 4)
        
        # Previous performance: varies
        prev_perf = round(np.clip(np.random.beta(3, 2), 0.0, 1.0), 4)
        
        # Organization priority
        org_priority = round(np.clip(np.random.beta(2, 2), 0.05, 1.0), 4)
        
        # Risk: generally low to moderate
        project_risk = round(np.clip(np.random.beta(2, 4), 0.0, 0.9), 4)
        
        # Past success rate
        past_success = round(np.clip(np.random.beta(4, 2), 0.1, 1.0), 4)
        
        # Budget
        budget_base = {
            "Education": (300000, 3000000),
            "Healthcare": (500000, 8000000),
            "Clean Water": (400000, 5000000),
            "Environment": (500000, 7000000),
            "Women Empowerment": (200000, 5000000),
            "Rural Development": (500000, 9000000),
            "Skill Development": (300000, 6500000),
        }
        bmin, bmax = budget_base[sector]
        requested_budget = int(random.randint(bmin // 10000, bmax // 10000) * 10000)
        
        # Beneficiaries
        beneficiaries = random.randint(100, 50000)
        
        # Existing funding
        existing_funding = int(random.randint(50000, 50000000))
        
        # Funding gap
        funding_gap = round(np.clip(community_need * 0.6 + (1 - existing_funding / 50000000) * 0.4 + np.random.normal(0, 0.08), 0.0, 1.0), 4)
        
        # Duration
        project_duration = random.choice([6, 12, 18, 24, 36])
        
        # NGO name
        ngo = random.choice(NGO_NAMES)
        
        # Project name
        project_name = f"{template_name} - {district}"
        
        # Proposal text
        proposal_text = template_text.format(n=f"{beneficiaries:,}", district=district)
        # Add more detail to proposal
        proposal_text += f" The project is proposed by {ngo} with a budget of INR {requested_budget:,} over {project_duration} months."
        proposal_text += f" This initiative targets the {sector.lower()} sector in {state}, focusing on communities with {'high' if community_need > 0.7 else 'moderate'} social need."
        if prev_perf > 0.7:
            proposal_text += f" The implementing organization has a proven track record with {prev_perf*100:.0f}% past performance rating."
        if project_risk < 0.3:
            proposal_text += " The project presents low implementation risk based on preliminary assessment."
        elif project_risk > 0.6:
            proposal_text += " Risk mitigation strategies are proposed to address identified implementation challenges."
        
        row = {
            "project_id": f"CSR-{i:04d}",
            "project_name": project_name,
            "sector": sector,
            "region": region,
            "state": state,
            "district": district,
            "latitude": lat,
            "longitude": lon,
            "beneficiaries": beneficiaries,
            "requested_budget": requested_budget,
            "previous_performance": prev_perf,
            "implementation_feasibility": feasibility,
            "community_need": community_need,
            "organization_priority": org_priority,
            "project_risk": project_risk,
            "existing_funding": existing_funding,
            "funding_gap": funding_gap,
            "project_duration": project_duration,
            "past_success_rate": past_success,
            "proposal_text": proposal_text,
            "ngo_name": ngo,
        }
        
        # Compute target
        row["social_impact_score"] = _compute_impact_score(row)
        
        records.append(row)
    
    df = pd.DataFrame(records)
    return df


def main():
    print("=" * 65)
    print("IMPACTLENSMAP — SYNTHETIC CSR DATASET GENERATOR")
    print("=" * 65)
    print()
    print("⚠️  DISCLAIMER: This generates SYNTHETIC data for demonstration.")
    print("    It does NOT represent real-world CSR statistics.")
    print()
    
    df = generate_dataset(n_records=800)
    
    # Save
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    csv_path = os.path.join(data_dir, "csr_projects.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} records to: {csv_path}")
    
    # Also generate regions.csv
    regions_data = []
    for state, info in STATES_DISTRICTS.items():
        for district in info["districts"]:
            lat, lon = _generate_coordinates(info)
            # Generate per-region metrics
            need = round(np.clip(np.random.beta(3, 2), 0.1, 1.0), 4)
            funding = int(random.randint(100000, 50000000))
            gap = round(np.clip(need * 0.5 + 0.3 + np.random.normal(0, 0.1), 0.0, 1.0), 4)
            regions_data.append({
                "state": state,
                "district": district,
                "latitude": lat,
                "longitude": lon,
                "population": random.randint(100000, 5000000),
                "need_score": need,
                "existing_funding": funding,
                "funding_gap_score": gap,
                "region_category": random.choice(REGIONS),
            })
    
    df_regions = pd.DataFrame(regions_data)
    regions_path = os.path.join(data_dir, "regions.csv")
    df_regions.to_csv(regions_path, index=False)
    print(f"Saved {len(df_regions)} region records to: {regions_path}")
    
    # Validation
    print("\n" + "=" * 65)
    print("DATASET VALIDATION")
    print("=" * 65)
    
    print(f"\n  Records: {len(df)}")
    print(f"  Sectors: {df['sector'].nunique()} ({', '.join(df['sector'].unique())})")
    print(f"  States: {df['state'].nunique()}")
    print(f"  Districts: {df['district'].nunique()}")
    print(f"  Budget Range: INR {df['requested_budget'].min():,.0f} – {df['requested_budget'].max():,.0f}")
    print(f"  Beneficiaries Range: {df['beneficiaries'].min():,} – {df['beneficiaries'].max():,}")
    print(f"  Impact Score Range: {df['social_impact_score'].min():.4f} – {df['social_impact_score'].max():.4f}")
    print(f"  Impact Score Mean: {df['social_impact_score'].mean():.4f}")
    print(f"  Impact Score Std: {df['social_impact_score'].std():.4f}")
    print(f"  Missing Values: {df.isnull().sum().sum()}")
    
    # Verify target distribution
    assert df["social_impact_score"].min() >= 0.0, "Impact score below 0!"
    assert df["social_impact_score"].max() <= 1.0, "Impact score above 1!"
    assert len(df) >= 500, f"Need at least 500 records, got {len(df)}"
    assert df.isnull().sum().sum() == 0, "Dataset has missing values!"
    
    print("\n  ✅ All validation checks PASSED!")
    print("\n  NOTE: This is synthetic data generated for demonstration purposes.")
    print("  It should NOT be presented as real CSR statistics.")


if __name__ == "__main__":
    main()
