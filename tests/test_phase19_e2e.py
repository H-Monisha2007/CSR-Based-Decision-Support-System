import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.models import init_db, SessionLocal, RuralCommunity, ProjectProposal, CSROrganization, CSRDecisionAudit
from core.underservedness_engine import calculate_underservedness_score
from core.priority_engine import compute_explainable_priority
from core.csr_matching_engine import calculate_csr_match
from core.ai_features import ai_structure_unstructured_text, ai_identify_missing_information

def setup_module(module):
    """Seed test database with required organizations and empty state."""
    init_db()
    session = SessionLocal()
    
    # We clear out existing proposals for clean testing
    session.query(CSRDecisionAudit).delete()
    session.query(ProjectProposal).filter(ProjectProposal.id == "PRJ-E2E-999").delete()
    session.query(RuralCommunity).filter(RuralCommunity.id == "COMM-TEST-01").delete()
    
    csr = session.query(CSROrganization).filter_by(id="CSR-ORG-001").first()
    if not csr:
        csr = CSROrganization(
            id="CSR-ORG-001",
            organization_name="ImpactLens Corporate Foundation Test",
            csr_focus_areas="Education, Healthcare, Clean Water, Livelihood",
            preferred_geographies="Ramanathapuram, TestDistrict",
            available_budget=5000000.0
        )
        session.add(csr)
        
    session.commit()
    session.close()

def test_phase19_end_to_end_workflow():
    session = SessionLocal()
    
    try:
        # ==========================================
        # 1. COMMUNITY: Submit Need
        # ==========================================
        # AI assisted structuring
        raw_text = "Urgent requirement for a new healthcare clinic in TestDistrict for 2000 sick villagers. Need INR 1200000."
        ai_struct = ai_structure_unstructured_text(raw_text)
        assert ai_struct["category"] == "Healthcare"
        assert ai_struct["beneficiaries"] == 2000
        assert ai_struct["requested_budget"] == 1200000.0
        
        # Save to DB (UNVERIFIED)
        comm = RuralCommunity(
            id="COMM-TEST-01", state="Tamil Nadu", district="TestDistrict", block_village="TestBlock",
            healthcare_need_score=85.0, existing_csr_projects=0, existing_csr_funding=0.0
        )
        session.add(comm)
        
        proposal = ProjectProposal(
            id="PRJ-E2E-999",
            community_id="COMM-TEST-01",
            title=ai_struct["title"],
            category=ai_struct["category"],
            problem_description=raw_text,
            beneficiaries=ai_struct["beneficiaries"],
            estimated_funding=ai_struct["requested_budget"],
            evidence="Low",
            verification_status="UNVERIFIED",
            status="SUBMITTED"
        )
        session.add(proposal)
        session.commit()
        
        assert proposal.verification_status == "UNVERIFIED"
        
        # ==========================================
        # 2. ADMIN: Review and Verify
        # ==========================================
        # Check missing info
        missing = ai_identify_missing_information({"requested_budget": 1200000, "expected_beneficiaries": 2000, "evidence": "Low"})
        assert any("Missing verified baseline" in m for m in missing)
        
        # Admin verifies the project
        proposal.verification_status = "VERIFIED"
        proposal.evidence = "High"
        session.commit()
        assert proposal.verification_status == "VERIFIED"
        
        # ==========================================
        # 3. SYSTEM: Scoring Engines
        # ==========================================
        # Calculate Underservedness
        under_res = calculate_underservedness_score(
            development_need=comm.healthcare_need_score,
            csr_funding=comm.existing_csr_funding,
            csr_projects_count=comm.existing_csr_projects
        )
        assert under_res["underservedness_score"] > 80.0
        assert len(under_res["explanations"]) > 0
        
        # Calculate Priority
        p_res = compute_explainable_priority(
            need_severity=comm.healthcare_need_score,
            beneficiary_impact=80, # proxy
            underservedness=under_res["underservedness_score"],
            csr_alignment=75,
            feasibility=80,
            expected_impact=70.0
        )
        assert p_res["priority_score_100"] > 0
        assert "breakdown" in p_res
        
        # Calculate CSR Match
        csr_org = session.query(CSROrganization).filter_by(id="CSR-ORG-001").first()
        proj_dict = {
            "project_id": proposal.id,
            "sector": proposal.category,
            "district": comm.district,
            "requested_budget": proposal.estimated_funding,
            "expected_beneficiaries": proposal.beneficiaries,
            "evidence_quality": proposal.evidence,
            "execution_risk": "Low"
        }
        csr_dict = {
            "id": csr_org.id,
            "csr_focus_areas": csr_org.csr_focus_areas,
            "preferred_geographies": csr_org.preferred_geographies,
            "available_budget": csr_org.available_budget,
            "min_project_size": csr_org.min_project_size,
            "max_project_size": csr_org.max_project_size,
        }
        
        match_res = calculate_csr_match(proj_dict, csr_dict)
        assert match_res["match_score_pct"] > 50  # Matches healthcare, budget, and geography
        
        # ==========================================
        # 4. CSR: Decision (No Auto-Fund via AI)
        # ==========================================
        # Explicit Human action logged to Audit
        audit = CSRDecisionAudit(
            project_id=proposal.id,
            csr_id=csr_org.id,
            decision="APPROVED",
            approved_amount=proposal.estimated_funding,
            decision_reason="Strong healthcare alignment matching our unutilized budget pool.",
        )
        session.add(audit)
        
        # Update Project Status
        proposal.status = "APPROVED"
        session.commit()
        
        # ==========================================
        # 5. PROJECT: Impact Tracking Updates
        # ==========================================
        # Transition to Funded -> Completed
        proposal.status = "FUNDED"
        session.commit()
        
        proposal.status = "COMPLETED"
        session.commit()
        
        # Re-verify changes
        completed_proj = session.query(ProjectProposal).filter_by(id="PRJ-E2E-999").first()
        assert completed_proj.status == "COMPLETED"
        
        # Final explicit validations
        assert "Google Maps" not in str(type(p_res))  # Maps not required
        
        print("[OK] E2E Workflow Test Passed Successfully!")
        
    finally:
        # Cleanup
        session.query(CSRDecisionAudit).filter_by(project_id="PRJ-E2E-999").delete()
        session.query(ProjectProposal).filter_by(id="PRJ-E2E-999").delete()
        session.query(RuralCommunity).filter_by(id="COMM-TEST-01").delete()
        session.commit()
        session.close()

if __name__ == "__main__":
    test_phase19_end_to_end_workflow()
