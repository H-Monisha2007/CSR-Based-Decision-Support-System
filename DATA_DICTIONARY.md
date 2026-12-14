# DATA DICTIONARY — ImpactLens AI Synthetic Demo Datasets

> **Disclaimer:** All datasets described in this document are **synthetic demo data** created specifically for hackathon prototyping and algorithmic optimization benchmarking. They do not represent official government or actual corporate CSR records.

---

## 1. `data/projects.csv`
Contains candidate CSR project proposals submitted by various Non-Governmental Organizations (NGOs) seeking funding.

| Column Name | Data Type | Allowed Values / Range | Description |
| :--- | :--- | :--- | :--- |
| `project_id` | String | `PRJ-001` to `PRJ-035` | Unique identification code for each project proposal. |
| `project_name` | String | Free text | Descriptive title of the CSR initiative. |
| `ngo_name` | String | Fictional NGO names | Name of the implementing partner / NGO. |
| `sector` | String | `Education`, `Healthcare`, `Clean Water`, `Environment`, `Women Empowerment`, `Rural Development`, `Skill Development` | Primary CSR focus sector under Schedule VII / thematic priorities. |
| `state` | String | `Tamil Nadu` | Target state of execution. |
| `district` | String | Tamil Nadu districts | Target district of implementation. |
| `region_type` | String | `Rural`, `Urban`, `Semi-Urban` | Demographic classification of the project site. |
| `requested_budget` | Integer | `₹400,000` to `₹17,000,000` | Total grant amount requested in Indian Rupees (INR). |
| `expected_beneficiaries` | Integer | `400` to `300,000` | Direct beneficiaries targeted by the intervention. |
| `duration_months` | Integer | `6`, `12`, `18`, `24`, `36` | Project execution timeline in months. |
| `project_description` | String | Free text | Concise summary of the project scope and goals. |
| `evidence_quality` | String | `High`, `Medium`, `Low` | Quality of historical impact proof, baseline studies, or pilot results. |
| `execution_risk` | String | `Low`, `Medium`, `High` | Assessed risk of execution delays, operational bottlenecks, or partner capacity. |
| `ngo_experience_years` | Integer | `1` to `20` | Track record and experience of the implementing NGO in years. |

---

## 2. `data/regional_need.csv`
Contains socio-economic deficit metrics and need indicators across target districts.

| Column Name | Data Type | Range | Description |
| :--- | :--- | :--- | :--- |
| `state` | String | `Tamil Nadu` | Target state. |
| `district` | String | Tamil Nadu districts | Target district name. |
| `poverty_score` | Float | `0.0` to `100.0` | Relative poverty index (higher score indicates higher poverty). |
| `healthcare_gap` | Float | `0.0` to `100.0` | Infrastructure and service deficit in healthcare. |
| `education_gap` | Float | `0.0` to `100.0` | School drop-out, literacy, and infrastructure deficit score. |
| `water_gap` | Float | `0.0` to `100.0` | Deficit in drinking water availability and quality. |
| `employment_gap` | Float | `0.0` to `100.0` | Youth unemployment and underemployment deficit index. |
| `overall_need_score` | Float | `0.0` to `100.0` | **Composite Social Need Index** calculated using documented weights. |

### Overall Need Score Calculation Formula
$$\text{Overall Need Score} = (0.30 \times \text{Poverty Score}) + (0.20 \times \text{Healthcare Gap}) + (0.20 \times \text{Education Gap}) + (0.15 \times \text{Water Gap}) + (0.15 \times \text{Employment Gap})$$

---

## 3. `data/csr_funding.csv`
Captures historical and active CSR funding distribution across target districts to evaluate funding saturation and equity gaps.

| Column Name | Data Type | Range | Description |
| :--- | :--- | :--- | :--- |
| `state` | String | `Tamil Nadu` | Target state. |
| `district` | String | Tamil Nadu districts | Target district name. |
| `existing_csr_funding` | Integer | `₹1,200,000` to `₹45,000,000` | Existing cumulative CSR funds allocated in INR. |
| `number_of_projects` | Integer | `1` to `48` | Number of currently active CSR projects in the district. |

---

## Strategic Trade-Off Matrices Introduced

The datasets intentionally model key real-world CSR trade-offs:
1. **High Need + Low Funding Gap**: Districts like *Dharmapuri*, *Ramanathapuram*, and *Viluppuram* have high overall need scores (>80) but low existing CSR funding (< ₹2M).
2. **Saturated Hotspots**: Districts like *Chennai* and *Coimbatore* have lower need scores (<30) but receive massive CSR funding (> ₹35M).
3. **Project Trade-Off Profiles**:
   - **Mass Reach / High Risk**: High beneficiary counts but low evidence quality.
   - **Gold Standard / High Cost**: High evidence quality, low risk, high social need, but expensive requested budgets.
   - **Cost Efficient / Low Need Area**: Low cost per beneficiary located in already saturated urban districts.

---

## 4. Phase 2 Metrics Engine Formulas & Rules

### Core Rule: Multi-Dimensional Preservation
ImpactLens AI **strictly refrains** from combining evaluation dimensions into a single monolithic "Impact Score". Each dimension is preserved separately for multi-objective optimization and decision explainability.

| Metric | Column Name | Formula / Mapping | Desirability Meaning |
| :--- | :--- | :--- | :--- |
| **Raw Cost Efficiency** | `raw_cost_efficiency` | $\frac{\text{expected\_beneficiaries}}{\text{requested\_budget} / 1,000,000}$ | Direct beneficiaries served per ₹1 Million INR spent. |
| **Normalized Cost Efficiency** | `cost_efficiency_score` | Min-Max Normalized `raw_cost_efficiency` $\in [0.0, 1.0]$ | Higher = More cost-effective reach. |
| **Evidence Score** | `evidence_score` | `High`: 1.0, `Medium`: 0.6, `Low`: 0.3 | Higher = Stronger empirical baseline / pilot proof. |
| **Risk Score** | `risk_score` | `Low`: 1.0, `Medium`: 0.6, `High`: 0.3 | Higher = Lower execution risk / higher desirability. |
| **Beneficiary Reach Score** | `beneficiary_reach_score` | Min-Max Normalized `expected_beneficiaries` $\in [0.0, 1.0]$ | Higher = Larger scale of direct impact. |
| **Regional Need Score** | `regional_need_score` | Min-Max Normalized `overall_need_score` $\in [0.0, 1.0]$ | Higher = Project addresses higher social deficit. |
| **Funding Gap Score** | `funding_gap_score` | Min-Max Normalized $\left(\frac{\text{overall\_need\_score}}{\text{existing\_csr\_funding}_{norm} + 0.01}\right) \in [0.0, 1.0]$ | Higher = Severe regional underfunding relative to need. |

