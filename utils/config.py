"""
Configuration Module for ImpactLensMap.
Centralizes paths, constants, and default parameters.
"""

import os
import scipy.stats

# ── Environment fixes for Windows OpenMP / TF / Scipy ──
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ── Project Root ──
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Directory Paths ──
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
TRAINING_DIR = os.path.join(PROJECT_ROOT, "training")

# ── Model Artifact Paths ──
DL_MODEL_PATH = os.path.join(MODELS_DIR, "impact_predictor.keras")
PREPROCESSING_PATH = os.path.join(MODELS_DIR, "preprocessing.pkl")
DL_METRICS_PATH = os.path.join(MODELS_DIR, "dl_model_metrics.json")
LEGACY_MODEL_PATH = os.path.join(MODELS_DIR, "csr_impact_model.pkl")

# ── Dataset Paths ──
CSR_DATASET_PATH = os.path.join(DATA_DIR, "csr_projects.csv")
REGIONS_PATH = os.path.join(DATA_DIR, "regions.csv")
PROJECTS_PATH = os.path.join(DATA_DIR, "projects.csv")
REGIONAL_NEED_PATH = os.path.join(DATA_DIR, "regional_need.csv")
CSR_FUNDING_PATH = os.path.join(DATA_DIR, "csr_funding.csv")

# ── Deep Learning Defaults ──
DL_CONFIG = {
    "random_seed": 42,
    "test_size": 0.15,
    "val_size": 0.15,
    "train_size": 0.70,
    "epochs": 200,
    "batch_size": 32,
    "learning_rate": 0.001,
    "early_stopping_patience": 20,
    "reduce_lr_patience": 10,
    "reduce_lr_factor": 0.5,
    "dropout_1": 0.30,
    "dropout_2": 0.20,
}

# ── Optimization Defaults ──
DEFAULT_OPTIMIZATION_WEIGHTS = {
    "predicted_impact": 0.40,
    "community_need": 0.25,
    "funding_gap": 0.15,
    "org_priority": 0.10,
    "feasibility": 0.10,
}

# ── Sectors & Regions ──
ALL_SECTORS = [
    "Education", "Healthcare", "Clean Water", "Environment",
    "Women Empowerment", "Rural Development", "Skill Development",
]

INDIAN_STATES = [
    "Tamil Nadu", "Karnataka", "Kerala", "Andhra Pradesh",
    "Maharashtra", "Rajasthan", "Uttar Pradesh", "Madhya Pradesh",
    "Gujarat", "West Bengal", "Odisha", "Bihar", "Jharkhand",
    "Chhattisgarh", "Assam",
]

# ── FastAPI ──
FASTAPI_HOST = "127.0.0.1"
FASTAPI_PORT = 8000

# Ensure directories exist
for d in [DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)
