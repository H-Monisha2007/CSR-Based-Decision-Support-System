"""
Migration & Sync Script for ImpactLens AI.
Populates SQLite database from existing CSV files without data loss.
"""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.data_loader import load_merged_dataset, load_regional_need, load_csr_funding
from core.metrics_engine import compute_project_metrics
from core.models import init_db, SessionLocal, RuralCommunity, ProjectProposal, CSROrganization

def run_migration():
    print("=================================================")
    print("STARTING DATABASE MIGRATION & DATA SEED SYNC")
    print("=================================================")

    init_db()
    session = SessionLocal()

    # 1. Migrate Rural Communities / Districts
    df_need = load_regional_need()
    df_funding = load_csr_funding()
    df_reg = pd.merge(df_need, df_funding, on=["state", "district"], how="outer")

    for idx, row in df_reg.iterrows():
        cid = f"COMM-{row['state'][:2].upper()}-{row['district'].replace(' ', '').upper()}"
        comm = session.query(RuralCommunity).filter_by(id=cid).first()
        if not comm:
            comm = RuralCommunity(
                id=cid,
                state=row["state"],
                district=row["district"],
                block_village=f"{row['district']} Central Block",
                population=45000,
                rural_population_percentage=85.0,
                healthcare_need_score=float(row.get("healthcare_gap", 50.0)),
                education_need_score=float(row.get("education_gap", 50.0)),
                water_need_score=float(row.get("water_gap", 50.0)),
                infrastructure_need_score=float(row.get("poverty_score", 50.0)),
                digital_connectivity_need_score=float(row.get("employment_gap", 50.0)),
                existing_csr_projects=int(row.get("number_of_projects", 0)),
                existing_csr_funding=float(row.get("existing_csr_funding", 0.0)),
                underservedness_score=float(row.get("overall_need_score", 50.0)) / 100.0,
                latitude=None,
                longitude=None
            )
            session.add(comm)

    session.commit()
    print(f"✅ Migrated {session.query(RuralCommunity).count()} Rural Community entities.")

    # 2. Migrate Project Proposals
    df_merged = compute_project_metrics(load_merged_dataset())

    for idx, row in df_merged.iterrows():
        pid = row["project_id"]
        cid = f"COMM-{row['state'][:2].upper()}-{row['district'].replace(' ', '').upper()}"
        
        prop = session.query(ProjectProposal).filter_by(id=pid).first()
        if not prop:
            prop = ProjectProposal(
                id=pid,
                community_id=cid,
                title=row["project_name"],
                category=row["sector"],
                problem_description=row["project_description"],
                beneficiaries=int(row["expected_beneficiaries"]),
                estimated_funding=float(row["requested_budget"]),
                evidence=row["evidence_quality"],
                verification_status=row.get("verification_status", "Community Submitted"),
                need_severity=float(row.get("regional_need_score", 0.5)),
                impact_score=float(row.get("beneficiary_reach_score", 0.5)),
                feasibility_score=float(row.get("risk_score", 0.5)),
                csr_alignment_score=float(row.get("cost_efficiency_score", 0.5)),
                priority_score=float(row.get("underservedness_index", 0.5)),
                status=row.get("impact_tracking_status", "Proposed")
            )
            session.add(prop)

    session.commit()
    print(f"✅ Migrated {session.query(ProjectProposal).count()} Project Proposal entities.")

    session.close()
    print("=================================================")
    print("[SUCCESS] DATABASE MIGRATION COMPLETED SUCCESSFULLY!")
    print("=================================================")

if __name__ == "__main__":
    run_migration()
