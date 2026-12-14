# ImpactLensMap — Deep Learning & NLP Enhanced CSR Portfolio Optimizer

> **"Don't ask which project is best. Find the best balanced portfolio."**

---

> ⚠️ **Disclaimer:** *This prototype uses synthetic demo data created strictly for demonstration. It does not represent official government records or actual confidential corporate CSR data.*

---

## 📌 Executive Summary

Companies face a critical challenge: limited CSR budgets and dozens of competing, high-impact project proposals. 

The core decision problem is **NOT** to identify a single "best" project. The real goal is to construct an **optimal, balanced portfolio** of projects within a strict budget constraint.

**ImpactLensMap** solves this using an advanced AI pipeline combining three powerful layers:
1. **Natural Language Processing (NLP):** Proposal text understanding and feature extraction.
2. **Deep Learning (TensorFlow/Keras):** Neural network for predicting expected social impact from proposal-time features.
3. **Operations Research (OR-Tools):** Mixed-Integer Linear Programming (MILP) to identify the optimal budget-feasible combination of projects.

---

## 🧠 INTELLIGENT AI PIPELINE

### 1. NLP Proposal Extractor
Raw text proposals are notoriously difficult to score objectively. ImpactLensMap includes an NLP module that:
- Uses **HuggingFace Zero-Shot Classification** (`facebook/bart-large-mnli`) to precisely identify the CSR Sector (e.g., Healthcare, Education, Rural Development).
- Extracts key numerical entities (budget, beneficiaries).
- Detects implicit implementation risk factors and target demographics using rule-based algorithms.
- **Offline-ready:** Defaults to keyword/regex extraction but seamlessly utilizes Transformers when `ENABLE_TRANSFORMERS=1` is set.

### 2. Deep Learning Impact Predictor (Keras MLP)
Instead of relying solely on heuristic formulas, the system uses a trained Neural Network to predict the `social_impact_score` (scale 0.0 - 1.0).
- **Architecture:** `Dense(128, ReLU) → BatchNorm → Dropout(0.3) → Dense(64) → Dropout(0.2) → Dense(32) → Dense(1, Sigmoid)`
- **Data Integrity:** Strict feature normalization through `CSRPreprocessor` prevents data leakage by restricting the model strictly to proposal-time features.
- **Explainable AI:** Approximate feature-influence calculations provide a transparent narrative explaining precisely *why* the model assigned a specific impact score.

### 3. OR-Tools Portfolio Optimization
Predictions feed into a MILP constraint solver that maximizes total **Portfolio Utility**.
- **Objective:** `Maximize sum(Utility_i * x_i)`
- **Utility Formula:** $0.40 \cdot Impact + 0.25 \cdot Need + 0.15 \cdot Gap + 0.10 \cdot Priority + 0.10 \cdot Feasibility$
- **Constraints Applied:** Total Budget, Max Number of Projects, Individual Sector Concentration Caps, Regional Concentration Caps, Maximum Risk Threshold.

---

## 🛠️ System Architecture

```text
[ Raw CSR Proposal Text ]
            ↓
[ NLP Proposal Extractor (Regex + HuggingFace Transformer) ]
            ↓
[ Structured Feature Engineering (CSRPreprocessor) ]
            ↓
[ Deep Learning Impact Predictor (TensorFlow/Keras MLP) ] → [ Explainability Engine ]
            ↓
[ Utility Scoring & Priority Weights ]
            ↓
[ Google OR-Tools MILP Solver (Budget, Sector, Risk Constraints) ]
            ↓
[ Recommended Portfolio & Explainability Engine ]
            ↓
[ FastAPI Backend / Streamlit Dashboard (Human-in-the-Loop) ]
```

---

## 💻 Tech Stack

- **Backend / API**: FastAPI, Uvicorn
- **Frontend / Dashboard**: Streamlit
- **Deep Learning**: TensorFlow, Keras
- **NLP**: HuggingFace Transformers, Regex
- **Optimization Solver**: Google OR-Tools (CBC MILP Solver)
- **Data Analytics**: Pandas, NumPy, Scikit-Learn
- **Testing**: PyTest

---

## 🚀 Installation & Running Locally

1. **Clone repository & Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate synthetic datasets & train Deep Learning model**:
   ```bash
   python training/generate_dataset.py
   python training/train_model.py
   python training/evaluate_model.py
   ```

3. **Run the Automated Test Suite**:
   ```bash
   python run_tests.py
   ```

4. **Launch the FastAPI Backend**:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

5. **Launch the Streamlit Dashboard (In a new terminal)**:
   ```bash
   streamlit run app.py
   ```

---

## 🧪 Evaluation Metrics
Evaluations are strictly measured on a held-out test set using actual neural network outputs. Results from typical runs:
- Test MAE (Mean Absolute Error): ~0.04 - 0.05
- Test RMSE: ~0.05 - 0.06
- Test R-Squared: ~0.50 - 0.60

*Note: Models are evaluated against the transparent synthetic data formula.*

---

## ⚠️ Limitations & Future Scope
- The current Deep Learning model relies on synthetic CSR data generated via beta distributions and noise. Production deployment requires genuine historical proposal schemas and measured outcomes.
- Current NLP pipeline extracts standard INR variants, but could be extended with advanced Named Entity Recognition models.
