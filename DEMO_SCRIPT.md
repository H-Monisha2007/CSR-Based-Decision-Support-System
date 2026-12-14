# ImpactLens AI — Official Hackathon Demo Script & Presentation Walkthrough

Use this step-by-step guide for presenting ImpactLens AI during hackathon judging and live demonstrations.

---

## 🎬 Demo Narrative Flow

### 1. Show the Problem & Core Philosophy (App Homepage `app.py`)
- **Action**: Open the homepage.
- **Narrative**: 
  > *"Corporate CSR committees manage limited annual budgets faced with dozens of high-quality proposals. The problem is NOT asking 'Which single project is best?'. The true challenge is finding the BEST BALANCED PORTFOLIO within strict financial and fairness constraints."*
- **Highlight**: Point out the 5 Core Guiding Principles (Budget-Aware, Need-Aware, Fairness-Constrained, Evidence-Aware, Human-in-the-Loop).

### 2. Explore Competing Candidate Projects (`1_Project_Explorer.py`)
- **Action**: Navigate to Page 1. Filter by Sector (`Healthcare`, `Education`) or District (`Dharmapuri`).
- **Narrative**:
  > *"Decision-makers can inspect 35 candidate proposals across Tamil Nadu. Notice that we display transparent multi-dimensional trade-off radar charts comparing Reach, Cost Efficiency, Evidence, Risk, and Need—without collapsing them into a fake universal score."*

### 3. Analyze Regional Need vs Funding Gap (`2_Regional_Need_Gap.py`)
- **Action**: Navigate to Page 2. Show the Scatter Matrix Quadrants.
- **Narrative**:
  > *"Our Need-Gap Engine identifies underfunded districts. The top-left quadrant highlights 'High Priority Gap' areas like Dharmapuri and Ariyalur—districts with severe socio-economic need but low existing CSR funding."*

### 4. Set Strategic Organizational Priorities (`3_Priority_Settings.py`)
- **Action**: Navigate to Page 3. Adjust sliders (e.g. increase `Social Need Weight` to 80).
- **Narrative**:
  > *"The AI does not secretly choose weights. Corporate leaders explicitly set slider weights to match their strategic mandate, and the engine automatically normalizes them to sum to 100%."*

### 5. Execute Portfolio Optimization & Set Constraints (`4_Portfolio_Optimizer.py`)
- **Action**: Navigate to Page 4. Keep budget at `₹1,00,00,000` (₹1 Crore).
- **Narrative**:
  > *"We now invoke Google OR-Tools CBC MILP solver. The engine selects an optimal portfolio of 8 projects allocating ₹94.6 Lakhs and reaching over 66,000 beneficiaries while satisfying budget, sector, and district concentration caps."*

### 6. Show Decision Explainability & Auditability
- **Action**: Scroll down Page 4 to the **💡 Decision Explainability & Auditability** section. Expand green selection rationale cards and gray non-selection cards.
- **Narrative**:
  > *"Every decision is audit-ready. The engine generates metric-backed reasons explaining WHY each project was selected or excluded based on budget limits and trade-off rankings."*

### 7. Run What-If Scenario Simulation (`5_What_If_Simulator.py`)
- **Action**: Navigate to Page 5. Click the **🔥 Quick Demo: Budget Reduced by 50%** preset button.
- **Narrative**:
  > *"What happens if the executive board cuts the CSR budget by 50% from ₹1 Crore to ₹50 Lakhs? With one click, we run parallel OR-Tools solvers. The system shows that 5 core projects are retained while 3 projects are dropped, automatically synthesizing an executive rationale narrative."*

### 8. Closing Statement
- **Action**: Return to the main screen.
- **Narrative**:
  > **"ImpactLens AI does not ask which project is best. It helps organizations find the best balanced portfolio."**
