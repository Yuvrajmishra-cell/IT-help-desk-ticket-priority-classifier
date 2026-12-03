# Help Desk Ticket Priority Classifier for an IT Team

An end-to-end supervised Machine Learning project that classifies IT support tickets into **Urgent**, **High**, and **Normal** priority levels, backed by exploratory data analysis, Pandas feature engineering, Scikit-learn model comparison using **Macro F1-score**, Joblib persistence, and an interactive **Streamlit** decision-support dashboard.

**Live Deployed App:** https://it-app-desk-ticket-priority-classifier-ipexttuhrhbzfcmljzgsxy.streamlit.app/

---

## 1. Problem Statement

IT help desk teams receive a continuous stream of support requests ranging from routine software installations and password resets to production database outages. When tickets are triaged manually:
- Critical incidents can sit unseen in a crowded queue, increasing business downtime.
- Engineers waste valuable time reading low-impact tickets before identifying urgent disruptions.

This project automates first-pass ticket prioritization by predicting priority (`Urgent`, `High`, or `Normal`) from the ticket description, number of affected users, critical system involvement, and time of reporting, while explaining the key factors behind each prediction.

---

## 2. Project Objectives

1. Generate a reproducible synthetic dataset of **1,200 realistic IT help desk tickets** (`random_state=42`) with natural variation and borderline cases.
2. Perform Exploratory Data Analysis (EDA) using **Pandas**, **Matplotlib**, and **Seaborn** to uncover how operational factors relate to ticket priority.
3. Build deterministic, reusable feature engineering (`models/feature_engineering.py`) shared between training and inference to eliminate train-serving skew.
4. Train and evaluate **DecisionTreeClassifier** and **RandomForestClassifier** on an 80/20 stratified split without data leakage.
5. Compare both models using **Accuracy**, **Macro Precision**, **Macro Recall**, and **Macro F1-Score**, and export the best-performing pipeline using **Joblib**.
6. Build an interactive **Streamlit** application (`app/streamlit_app.py`) that displays the predicted priority, confidence breakdown, supporting justification, and a prominent warning banner for **Urgent** tickets.

---

## 3. Technologies Used

| Category | Tools / Libraries |
|---|---|
| **Programming Language** | Python 3.13 |
| **Data Manipulation & Feature Engineering** | Pandas, NumPy |
| **Machine Learning & Evaluation** | Scikit-learn (`DecisionTreeClassifier`, `RandomForestClassifier`, `ColumnTransformer`, `OneHotEncoder`, `Pipeline`) |
| **Data Visualization** | Matplotlib, Seaborn |
| **Model Persistence** | Joblib |
| **Web Application** | Streamlit |
| **Experimentation & Reporting** | Jupyter Notebook |

---

## 4. Project Folder Structure

```text
help-desk-priority-classifier/
├── app/
│   └── streamlit_app.py                   # Interactive Streamlit web dashboard
├── dataset/
│   ├── generate_dataset.py                # Reproducible synthetic dataset generator (seed=42)
│   └── helpdesk_tickets.csv               # Generated 1,200-ticket IT support dataset
├── models/
│   ├── __init__.py                        # Package marker
│   ├── feature_engineering.py             # Shared feature engineering logic (training + app)
│   ├── best_priority_model.joblib         # Saved winning Scikit-learn Pipeline
│   ├── preprocessor.joblib                # Fitted ColumnTransformer (OneHotEncoder + numeric)
│   └── model_metadata.json                # Evaluation metrics, feature lists, and class labels
├── notebooks/
│   └── helpdesk_priority_classifier.ipynb # Complete 26-section EDA, training & evaluation notebook
├── screenshots/
│   ├── 01_priority_distribution.png       # Target class distribution chart
│   ├── 02_affected_users_by_priority.png  # Affected users boxplot by priority
│   ├── 03_critical_system_vs_priority.png # Critical system vs priority stacked bar chart
│   ├── 04_report_hour_distribution.png    # Ticket report hour stacked histogram
│   ├── 05_model_macro_f1_comparison.png   # Decision Tree vs Random Forest Macro F1 chart
│   ├── 06_confusion_matrices.png          # Side-by-side confusion matrices
│   ├── landing_page.png                   # Streamlit app landing screen
│   ├── test_case_1_urgent.png             # Demo Test Case 1 (Urgent) result
│   ├── test_case_2_high.png               # Demo Test Case 2 (High) result
│   └── test_case_3_normal.png             # Demo Test Case 3 (Normal) result
├── .gitignore                             # Excludes venv, caches, and checkpoints
├── README.md                              # Project documentation
└── requirements.txt                       # Python package dependencies
```

---

## 5. Dataset Description

The synthetic dataset (`dataset/helpdesk_tickets.csv`) is generated via `dataset/generate_dataset.py` with a fixed random seed (`RANDOM_SEED = 42`) so all results are 100% reproducible.

- **Total Records**: `1,200` tickets (`0` missing values, `0` duplicate rows, `1,200` unique `ticket_id` values from `TKT-1001` to `TKT-2200`)
- **Columns**:
  1. `ticket_id`: Unique ticket identifier (`TKT-1001` to `TKT-2200`).
  2. `ticket_text`: Realistic IT support description incorporating urgency keywords (`down`, `urgent`, `critical`, `failure`, `outage`, `unable`, `blocked`, `error`, `not working`, `slow`) across critical and non-critical systems.
  3. `affected_users`: Number of impacted users (`1` to `250`, mean `39.88`, median `11`).
  4. `critical_system`: Binary flag (`1` = core business system such as Production Database, Payment Gateway, SSO, ERP; `0` = non-critical tool such as Office Printer, Internal Wiki, Projector).
  5. `report_hour`: Hour of the day the ticket was submitted (`0` to `23`).
  6. `priority`: Target label (`Normal`, `High`, `Urgent`).

- **Class Distribution**:
  - **Normal**: `453` tickets (`37.75%`)
  - **Urgent**: `393` tickets (`32.75%`)
  - **High**: `354` tickets (`29.50%`)

- **Realism & Borderline Cases**: Includes realistic edge scenarios such as single-user tickets containing exaggerated keywords (`"Urgent"` for a minor personal printer issue), widespread non-critical outages, and off-hours incidents, along with small Gaussian triage noise so models must learn combined multi-feature patterns rather than a single trivial rule.

### Exploratory Data Analysis (EDA) Visuals

![Priority Distribution](screenshots/01_priority_distribution.png)
![Affected Users by Priority](screenshots/02_affected_users_by_priority.png)
![Critical System vs Priority](screenshots/03_critical_system_vs_priority.png)
![Report Hour Distribution](screenshots/04_report_hour_distribution.png)

---

## 6. Feature Engineering Explanation

All feature transformations live in `models/feature_engineering.py` and are imported identically by both the Jupyter Notebook and the Streamlit application:

1. **`urgency_keyword_count`**: Uses case-insensitive word-boundary regex matching (`\b...\b`) across 10 tracked urgency keywords (`down`, `urgent`, `critical`, `failure`, `outage`, `unable`, `blocked`, `error`, `not working`, `slow`), including common plural forms (`errors`, `failures`, `outages`).
2. **`affected_users_band`**: Groups `affected_users` into three interpretable impact bands:
   - `Low`: `1–5` users
   - `Medium`: `6–25` users
   - `High`: `> 25` users
3. **`critical_system` & `report_hour`**: Retained as binary (`0`/`1`) and numeric (`0–23`) features alongside raw `affected_users`.
4. **Leakage-Free Encoding**: `affected_users_band` is one-hot encoded using `OneHotEncoder(categories=[["Low", "Medium", "High"]], handle_unknown="ignore")` inside a Scikit-learn `ColumnTransformer` + `Pipeline`. Encoding parameters are fitted **strictly on the training split (`X_train`)** after the stratified 80/20 train-test split (`960` train / `240` test, `random_state=42`).

---

## 7. Algorithms Explained

### Decision Tree Classifier (`DecisionTreeClassifier`)
A Decision Tree learns a hierarchy of `if–else` split rules (for example, checking `critical_system == 1`, `affected_users > 25`, or `urgency_keyword_count >= 2`) by choosing splits that maximize class purity (Gini impurity).
- **Strength**: Very easy to visualize and explain rule by rule.
- **Weakness**: A single unconstrained tree can overfit noise and borderline tickets in the training set, reducing accuracy on unseen tickets.

### Random Forest Classifier (`RandomForestClassifier`)
A Random Forest is an **ensemble** method (bagging + random feature subsampling) that trains many independent decision trees on bootstrap samples of the training data and combines their predictions by averaging class probabilities.
- In this project, we train `200` depth-limited trees (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=3`, `random_state=42`).
- **Strength**: Averaging across 200 diverse trees lowers variance, handles noisy borderline cases much better, and achieves stronger generalization on unseen tickets.

---

## 8. Model Evaluation & Macro F1 Comparison

### Why Macro F1-Score?
In multi-class ticket triage (`Normal`, `High`, `Urgent`), class sizes are unequal and misclassifying an `Urgent` outage is far more costly than misclassifying a `Normal` ticket. Plain accuracy can look high simply by favoring the largest class. **Macro F1-score** computes the F1-score independently for every class and takes the unweighted mean (`(F1_Normal + F1_High + F1_Urgent) / 3`), giving equal importance to all three priority levels.

### Test Set Results (240 Stratified Unseen Tickets)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
|---|---|---|---|---|
| `DecisionTreeClassifier` (`random_state=42`) | `0.8625` | `0.8595` | `0.8590` | `0.8583` |
| `RandomForestClassifier` (`n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42`) | **`0.9208`** | **`0.9179`** | **`0.9195`** | **`0.9181`** |

- **Selected Model**: `RandomForestClassifier`, outperforming `DecisionTreeClassifier` by **`+0.0598` Macro F1-score** (`0.9181` vs. `0.8583`) and `+5.83%` Accuracy (`0.9208` vs. `0.8625`).

![Macro F1 Comparison](screenshots/05_model_macro_f1_comparison.png)
![Confusion Matrices](screenshots/06_confusion_matrices.png)

---

## 9. Setup & Usage Instructions

### Install Dependencies
```bash
cd help-desk-priority-classifier

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install all required libraries
pip install -r requirements.txt
```

### (Optional) Regenerate Synthetic Dataset
```bash
python dataset/generate_dataset.py
```

### Execute the Jupyter Notebook
Open interactively:
```bash
jupyter notebook notebooks/helpdesk_priority_classifier.ipynb
```
Or run end-to-end from the terminal:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/helpdesk_priority_classifier.ipynb
```

### Run the Streamlit Application
**Live Demo:** https://it-app-desk-ticket-priority-classifier-ipexttuhrhbzfcmljzgsxy.streamlit.app/

Or run locally:
```bash
streamlit run app/streamlit_app.py
```
Then open **http://localhost:8501** in your browser.

---

## 10. Sample Predictions & Application Screenshots

### Landing Page
![Streamlit App Landing Page](screenshots/landing_page.png)

### Verified Demonstration Test Cases

| Case | Ticket Description | Inputs (`Users`, `Critical`, `Hour`) | Predicted Priority (Confidence) | Screenshot |
|---|---|---|---|---|
| **1. Urgent** | *"The main company server is completely down. All employees are unable to access the critical database. Immediate assistance required."* | `150`, `Yes`, `10:00` | **`Urgent`** (`99.8%`) — displays `st.warning` escalation alert | [test_case_1_urgent.png](screenshots/test_case_1_urgent.png) |
| **2. High** | *"Several employees are experiencing repeated errors while accessing the office network. Work is being delayed."* | `15`, `No`, `14:00` | **`High`** (`70.1%`) — displays `st.info` queue-priority message | [test_case_2_high.png](screenshots/test_case_2_high.png) |
| **3. Normal** | *"Please install a PDF reader on my computer when convenient. There is no immediate impact on my work."* | `1`, `No`, `16:00` | **`Normal`** (`99.3%`) — displays `st.success` standard workflow message | [test_case_3_normal.png](screenshots/test_case_3_normal.png) |

#### Test Case 1 — Urgent Ticket
![Test Case 1 - Urgent Ticket](screenshots/test_case_1_urgent.png)

#### Test Case 2 — High Priority Ticket
![Test Case 2 - High Priority Ticket](screenshots/test_case_2_high.png)

#### Test Case 3 — Normal Priority Ticket
![Test Case 3 - Normal Priority Ticket](screenshots/test_case_3_normal.png)

---

## 11. Why IT Ticket Priority Rules Should Be Reviewed Every Quarter

An IT ticket priority classifier is not a "train once and forget" system. In real organizations, **priority rules, keyword lists, and model weights should be reviewed and retrained every quarter (every 3 months)** for four key reasons:

1. **Changes in IT Infrastructure**: Migrating services to the cloud, introducing high-availability failover, or retiring legacy hardware changes how severely a failure impacts users. A component that once caused a company-wide outage may become fault-tolerant, while a new API gateway can become a single point of failure.
2. **Evolving Business Requirements & SLAs**: Seasonal peaks (e.g., tax/payroll runs, exam portals, holiday e-commerce traffic), new client contracts, or updated Service Level Agreements (SLAs) shift which issues require immediate `Urgent` escalation versus `High` turnaround.
3. **Changes in System Criticality**: As companies grow, an internal dashboard or messaging integration may become customer-facing or tied into authentication/billing—requiring its `critical_system` classification to be promoted from `0` to `1` (and deprecated tools downgraded to `0`).
4. **Shifting Incident Patterns & Language**: New software tools introduce new error phrasing and keywords, remote/hybrid schedules shift off-hours traffic patterns (`report_hour`), and team sizes change what counts as `Low`, `Medium`, or `High` `affected_users_band`. Quarterly reviews prevent **concept drift** and keep automated triage accurate and trustworthy.

---

## 12. Conclusion

This project demonstrates a complete, leak-free Machine Learning workflow for IT help desk ticket prioritization. By combining simple domain-driven feature engineering with a regularized `RandomForestClassifier` (`0.9181` Macro F1-score) and deploying it through an explainable Streamlit dashboard, IT teams gain fast, consistent triage recommendations with clear human-readable justifications and immediate alerts for urgent incidents.

---

## 13. Limitations & Future Improvements

### Current Limitations
- **Synthetic Data**: Trained on `1,200` synthetically generated tickets rather than real historical enterprise ticketing logs (e.g., Jira Service Management or ServiceNow).
- **Keyword-Based NLP**: Relies on counting `10` predefined urgency keywords, so unseen synonyms (e.g., `"crashed"`, `"unreachable"`, `"frozen"`) are not captured unless added to `URGENCY_KEYWORDS`.
- **Static Thresholds**: `affected_users_band` boundaries (`1–5`, `6–25`, `>25`) are fixed for a medium-sized organization and would need tuning for small startups or large enterprises.

### Future Improvements
- **Richer Text Modeling**: Combine tabular features with **TF-IDF** or lightweight **sentence embeddings** to capture broader phrasing and semantic urgency.
- **Human-in-the-Loop Feedback**: Log IT staff overrides in the Streamlit app so corrected tickets feed directly into quarterly model retraining.
- **Ticketing & Alert Integrations**: Connect predictions to Slack/Microsoft Teams webhooks for automatic `Urgent` incident alerts and Jira/ServiceNow ticket routing.
