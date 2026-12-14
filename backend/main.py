"""
FastAPI Backend Application for ImpactLensMap.

Run with:
    python -m uvicorn backend.main:app --reload --port 8000
"""

import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routes import router

app = FastAPI(
    title="ImpactLensMap API",
    description=(
        "An AI-powered CSR decision-support platform combining Transformer-based "
        "proposal understanding, Deep Learning-based impact prediction, "
        "geospatial need analysis, and constraint-based portfolio optimization."
    ),
    version="2.0.0",
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router)


@app.get("/")
def root():
    return {
        "system": "ImpactLensMap — CSR Decision Support Platform",
        "version": "2.0.0",
        "status": "online",
        "pipeline": [
            "CSR Proposal / Data",
            "Data Preprocessing",
            "NLP / Transformer Proposal Extractor",
            "Deep Learning Impact Predictor (Keras MLP)",
            "Need & Funding Gap Analysis",
            "OR-Tools MILP Portfolio Optimizer",
            "Streamlit Dashboard",
        ],
        "endpoints": [
            "GET  /projects",
            "POST /predict-impact",
            "POST /extract-proposal",
            "POST /optimize",
            "POST /what-if",
            "GET  /model-metrics",
            "GET  /regions",
            "GET  /funding-gaps",
        ],
        "human_in_the_loop": "AI-generated decision support — final funding decisions remain with human CSR reviewers.",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
