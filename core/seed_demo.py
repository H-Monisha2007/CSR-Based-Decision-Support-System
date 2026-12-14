"""
Realistic Demo Data Generator for ImpactLens AI.
Populates SQLite database (data/impactlens.db) with:
- 20 Rural Communities / Districts
- 30 Project Proposals
- 10 CSR Corporate Organizations

HIGHLIGHT DEMO SCENARIO:
- PRJ-001 (Kadaladi Solar Water Plant): High Need (92), 0 Existing CSR Projects, Low CSR Funding (₹0), High Beneficiaries (3,500).
- Flagship "Potentially Underserved CSR Opportunity" (Priority Score: 96/100, Underservedness: 98/100).
"""

import os
import sys
import random
import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.models import init_db, SessionLocal, RuralCommunity, ProjectProposal, CSROrganization, CSRMatch

def seed_demo_data():
    init_db()
    session = SessionLocal()

    # Clear existing demo records to prevent duplicates
    session.query(CSRMatch).delete()
    session.query(ProjectProposal).delete()
    session.query(RuralCommunity).delete()
    session.query(CSROrganization).delete()
    session.commit()

    print("Generating 20 Rural Communities...")
    
    DISTRICTS = [
        ("Tamil Nadu", "Ramanathapuram", "Kadaladi Block", 92.0, 0, 0.0), # Flagship Underserved
        ("Tamil Nadu", "Pudukkottai", "Gandarvakkottai", 88.0, 1, 500000.0),
        ("Tamil Nadu", "Dharmapuri", "Harur Block", 85.0, 1, 800000.0),
        ("Tamil Nadu", "Cuddalore", "Kurinjipadi", 82.0, 2, 1200000.0),
        ("Tamil Nadu", "Viluppuram", "Gingee Block", 80.0, 2, 1500000.0),
        ("Tamil Nadu", "Tiruvannamalai", "Polur Block", 78.0, 1, 600000.0),
        ("Tamil Nadu", "Nagapattinam", "Kilvelur Block", 76.0, 2, 1100000.0),
        ("Tamil Nadu", "Ariyalur", "Sendurai Block", 75.0, 0, 200000.0),
        ("Tamil Nadu", "Perambalur", "Veppanthattai", 74.0, 1, 400000.0),
        ("Tamil Nadu", "Sivaganga", "Kalayarkoil", 72.0, 2, 1000000.0),
        ("Tamil Nadu", "Thanjavur", "Orathanadu", 68.0, 3, 2500000.0),
        ("Tamil Nadu", "Theni", "Kambam Block", 65.0, 4, 3000000.0),
        ("Tamil Nadu", "Dindigul", "Nattam Block", 62.0, 3, 2200000.0),
        ("Tamil Nadu", "Karur", "Kavindapadi", 58.0, 4, 3500000.0),
        ("Tamil Nadu", "Salem", "Attur Block", 55.0, 5, 5000000.0),
        ("Tamil Nadu", "Erode", "Bhavani Block", 50.0, 6, 6000000.0),
        ("Tamil Nadu", "Tiruchirappalli", "Lalgudi Block", 48.0, 6, 6500000.0),
        ("Tamil Nadu", "Coimbatore", "Pollachi Block", 40.0, 8, 9000000.0),
        ("Tamil Nadu", "Tiruppur", "Dharapuram", 38.0, 7, 8500000.0),
        ("Tamil Nadu", "Nilgiris", "Gudalur Block", 35.0, 5, 4500000.0)
    ]

    comm_entities = []
    for idx, (st, dist, blk, need_score, exist_proj, exist_fund) in enumerate(DISTRICTS, 1):
        cid = f"COMM-{idx:03d}"
        c = RuralCommunity(
            id=cid,
            state=st,
            district=dist,
            block_village=blk,
            population=random.randint(25000, 85000),
            rural_population_percentage=random.uniform(75.0, 95.0),
            healthcare_need_score=need_score if idx % 2 == 0 else 50.0,
            education_need_score=need_score if idx % 3 == 0 else 50.0,
            water_need_score=need_score,
            infrastructure_need_score=need_score - 5.0,
            digital_connectivity_need_score=need_score - 10.0,
            existing_csr_projects=exist_proj,
            existing_csr_funding=exist_fund,
            underservedness_score=min(1.0, max(0.1, (need_score / 100.0) * (1.0 - exist_fund / 10000000.0)))
        )
        session.add(c)
        comm_entities.append(c)
    session.commit()

    print("Generating 30 Project Proposals...")
    CATEGORIES = ["Water & Sanitation", "Healthcare", "Education", "Infrastructure", "Digital Connectivity", "Livelihood", "Rural Development"]
    
    # 1. FLAGSHIP UNDERSERVED PROPOSAL (PRJ-001)
    flagship = ProjectProposal(
        id="PRJ-001",
        community_id="COMM-001",
        title="Kadaladi Solar Water Purification & RO Plant (DEMO FLAGSHIP)",
        category="Water & Sanitation",
        problem_description="Kadaladi block has 3,500 rural residents experiencing severe groundwater salinity. Zero active CSR projects exist. Critical need for solar-powered RO purification.",
        beneficiaries=3500,
        estimated_funding=1500000.0,
        evidence="High",
        verification_status="VERIFIED",
        need_severity=0.92,
        impact_score=0.95,
        feasibility_score=0.88,
        csr_alignment_score=0.90,
        priority_score=0.96,
        status="VERIFIED"
    )
    session.add(flagship)

    # 29 Additional Varied Proposals
    for i in range(2, 31):
        pid = f"PRJ-{i:03d}"
        comm = comm_entities[i % len(comm_entities)]
        cat = CATEGORIES[i % len(CATEGORIES)]
        b_cnt = random.randint(300, 4500)
        req_f = float(random.randint(3, 45) * 100000)
        verif = "VERIFIED" if i % 2 == 0 else ("PARTIALLY VERIFIED" if i % 3 == 0 else "UNVERIFIED")
        
        prop = ProjectProposal(
            id=pid,
            community_id=comm.id,
            title=f"{comm.district} Rural {cat} Project (DEMO-{i})",
            category=cat,
            problem_description=f"Demonstration proposal addressing {cat.lower()} deficit in {comm.block_village}, {comm.district}.",
            beneficiaries=b_cnt,
            estimated_funding=req_f,
            evidence="High" if verif == "VERIFIED" else "Medium",
            verification_status=verif,
            need_severity=round(random.uniform(0.4, 0.95), 2),
            impact_score=round(random.uniform(0.5, 0.95), 2),
            feasibility_score=round(random.uniform(0.6, 0.9), 2),
            csr_alignment_score=round(random.uniform(0.5, 0.9), 2),
            priority_score=round(random.uniform(0.45, 0.94), 2),
            status="SUBMITTED" if verif == "UNVERIFIED" else "VERIFIED"
        )
        session.add(prop)
    session.commit()

    print("Generating 10 CSR Organizations...")
    CSR_ORGS = [
        ("CSR-ORG-001", "ImpactLens Corporate Foundation", "Education, Healthcare, Water & Sanitation, Rural Development", "Ramanathapuram, Pudukkottai, Dharmapuri, Cuddalore", 15000000.0),
        ("CSR-ORG-002", "Tata Sustainable CSR Fund", "Water & Sanitation, Infrastructure, Livelihood", "Ramanathapuram, Nagapattinam, Cuddalore", 25000000.0),
        ("CSR-ORG-003", "Infosys Foundation Rural Empowerment", "Education, Digital Connectivity, Healthcare", "Viluppuram, Tiruvannamalai, Ariyalur", 20000000.0),
        ("CSR-ORG-004", "Reliance Foundation Rural Trust", "Livelihood, Rural Development, Water & Sanitation", "Ramanathapuram, Sivaganga, Perambalur", 30000000.0),
        ("CSR-ORG-005", "HDFC Parivartan CSR Initiative", "Education, Healthcare, Financial Literacy", "Pudukkottai, Thanjavur, Theni", 18000000.0),
        ("CSR-ORG-006", "Wipro Cares Community Trust", "Digital Connectivity, Education, Environment", "Coimbatore, Salem, Erode", 12000000.0),
        ("CSR-ORG-007", "Mahindra Rise Rural Development", "Infrastructure, Water & Sanitation, Agriculture", "Dharmapuri, Krishnagiri, Karur", 16000000.0),
        ("CSR-ORG-008", "ITC Mission Sunehra Kal", "Water & Sanitation, Livelihood, Rural Development", "Ramanathapuram, Pudukkottai, Dindigul", 22000000.0),
        ("CSR-ORG-009", "L&T Public Charitable Trust", "Infrastructure, Healthcare, Technical Skill", "Cuddalore, Viluppuram, Chengalpattu", 28000000.0),
        ("CSR-ORG-100", "Axis Bank Foundation", "Livelihood, Women Empowerment, Education", "Ariyalur, Perambalur, Nagapattinam", 14000000.0)
    ]

    for cid, name, focus, geos, budget in CSR_ORGS:
        c_org = CSROrganization(
            id=cid,
            organization_name=f"{name} (DEMO)",
            description=f"Corporate CSR entity funding {focus}.",
            csr_focus_areas=focus,
            preferred_states="Tamil Nadu",
            preferred_geographies=geos,
            available_budget=budget,
            min_project_size=100000.0,
            max_project_size=5000000.0,
            beneficiary_preferences="Rural Communities, Women, Youth",
            project_preferences="High Evidence Quality, Verified Baseline"
        )
        session.add(c_org)
    session.commit()
    session.close()

    print("SUCCESS: Seeded 20 Rural Communities, 30 Project Proposals, and 10 CSR Orgs!")

if __name__ == "__main__":
    seed_demo_data()
