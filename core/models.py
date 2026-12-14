"""
Database Models & ORM Layer for ImpactLens AI.
Defines SQLAlchemy models for:
1. RuralCommunity / District
2. ProjectProposal
3. CSROrganization
4. CSRMatch

Provides auto-migration and CSV data seed sync.
"""

import os
from sqlalchemy import create_engine, Column, Integer, String, Float, ForeignKey, Text, Boolean, DateTime
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
import datetime

Base = declarative_base()

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "impactlens.db")
ENGINE = create_engine(f"sqlite:///{DB_PATH}", echo=False)
SessionLocal = sessionmaker(bind=ENGINE)


class RuralCommunity(Base):
    """1. Rural Community / District Entity"""
    __tablename__ = "rural_communities"

    id = Column(String, primary_key=True)
    state = Column(String, nullable=False, index=True)
    district = Column(String, nullable=False, index=True)
    block_village = Column(String, nullable=False)
    population = Column(Integer, default=50000)
    rural_population_percentage = Column(Float, default=85.0)
    
    # Needs Scores (0.0 - 100.0)
    healthcare_need_score = Column(Float, default=50.0)
    education_need_score = Column(Float, default=50.0)
    water_need_score = Column(Float, default=50.0)
    infrastructure_need_score = Column(Float, default=50.0)
    digital_connectivity_need_score = Column(Float, default=50.0)
    
    existing_csr_projects = Column(Integer, default=0)
    existing_csr_funding = Column(Float, default=0.0)
    underservedness_score = Column(Float, default=0.5, index=True)
    
    # Optional Geo coordinates
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)

    # Relationships
    proposals = relationship("ProjectProposal", back_populates="community")


class ProjectProposal(Base):
    """2. Project Proposal Entity"""
    __tablename__ = "project_proposals"

    id = Column(String, primary_key=True)
    community_id = Column(String, ForeignKey("rural_communities.id"), nullable=True, index=True)
    title = Column(String, nullable=False)
    category = Column(String, nullable=False, index=True)
    problem_description = Column(Text, nullable=True)
    beneficiaries = Column(Integer, default=0)
    estimated_funding = Column(Float, default=0.0)
    evidence = Column(String, default="Medium")
    verification_status = Column(String, default="Community Submitted", index=True)
    
    need_severity = Column(Float, default=0.5)
    impact_score = Column(Float, default=0.5)
    feasibility_score = Column(Float, default=0.5)
    csr_alignment_score = Column(Float, default=0.5)
    priority_score = Column(Float, default=0.5, index=True)
    status = Column(String, default="Proposed", index=True)

    # Relationships
    community = relationship("RuralCommunity", back_populates="proposals")
    matches = relationship("CSRMatch", back_populates="proposal")


class CSROrganization(Base):
    """3. CSR Organization Entity"""
    __tablename__ = "csr_organizations"

    id = Column(String, primary_key=True)
    organization_name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    
    # CSR Focus & Geography
    csr_focus_areas = Column(String, nullable=True)  # Comma-separated sectors
    preferred_states = Column(String, default="Tamil Nadu")
    preferred_geographies = Column(String, nullable=True)  # Comma-separated districts
    
    # Funding Configuration
    available_budget = Column(Float, default=10000000.0)
    min_project_size = Column(Float, default=100000.0)
    max_project_size = Column(Float, default=5000000.0)
    
    # Preferences
    beneficiary_preferences = Column(String, nullable=True)
    project_preferences = Column(String, nullable=True)

    # Relationships
    matches = relationship("CSRMatch", back_populates="csr_org")


class CSRMatch(Base):
    """4. CSR Match Entity"""
    __tablename__ = "csr_matches"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(String, ForeignKey("project_proposals.id"), nullable=False, index=True)
    csr_id = Column(String, ForeignKey("csr_organizations.id"), nullable=False, index=True)
    match_score = Column(Float, default=0.0)
    matching_reasons = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    # Relationships
    proposal = relationship("ProjectProposal", back_populates="matches")
    csr_org = relationship("CSROrganization", back_populates="matches")


class CSRDecisionAudit(Base):
    """5. Human CSR Decision Audit Trail Entity"""
    __tablename__ = "csr_decision_audits"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(String, ForeignKey("project_proposals.id"), nullable=False, index=True)
    csr_id = Column(String, ForeignKey("csr_organizations.id"), nullable=False, index=True)
    decision = Column(String, nullable=False, index=True)  # SHORTLISTED, UNDER REVIEW, APPROVED, DECLINED, FUNDED
    approved_amount = Column(Float, default=0.0)
    decision_reason = Column(String, nullable=True)
    decision_notes = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)


def init_db():
    """Initializes tables and populates realistic demo data if empty."""
    Base.metadata.create_all(bind=ENGINE)
    
    session = SessionLocal()

    # Seed Default CSR Organization & Demo Data if not exists
    if session.query(CSROrganization).count() == 0:
        session.close()
        try:
            from core.seed_demo import seed_demo_data
            seed_demo_data()
        except Exception as e:
            print(f"Demo seeding note: {e}")
    else:
        session.close()


if __name__ == "__main__":
    init_db()
    print("Database models initialized successfully.")
