"""
IT Help Desk Ticket Priority Classifier - Streamlit Dashboard
-----------------------------------------------------------
Interactive web application that loads the trained ML pipeline from models/
and predicts whether an IT support ticket is Urgent, High, or Normal priority.

To ensure 100% consistency with model training, this app reuses the exact same
feature engineering module (models/feature_engineering.py) and fitted
Scikit-learn Pipeline (models/best_priority_model.joblib).
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Path Configuration & Shared Feature Engineering Import
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.feature_engineering import (  # noqa: E402
    FEATURE_COLUMNS,
    URGENCY_KEYWORDS,
    engineer_features,
    find_matched_keywords,
)

MODEL_PATH = PROJECT_ROOT / "models" / "best_priority_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

# ---------------------------------------------------------------------------
# 2. Page Configuration & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IT Help Desk Ticket Priority Classifier",
    page_icon="🎫",
    layout="wide",
)

st.markdown(
    """
    <style>
    .priority-badge {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        color: white;
        font-weight: 700;
        font-size: 1.4rem;
        text-align: center;
        margin-bottom: 0.75rem;
    }
    .priority-urgent {
        background: linear-gradient(135deg, #d32f2f, #b71c1c);
        border: 2px solid #ff8a80;
    }
    .priority-high {
        background: linear-gradient(135deg, #f57c00, #e65100);
        border: 2px solid #ffd180;
    }
    .priority-normal {
        background: linear-gradient(135deg, #2e7d32, #1b5e20);
        border: 2px solid #a5d6a7;
    }
    .factor-box {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 1rem 1.2rem;
        border-radius: 0.6rem;
        border-left: 4px solid #1976d2;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 3. Cached Resource Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_trained_model():
    """Load the saved Scikit-learn Pipeline (preprocessor + best classifier)."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_model_metadata() -> Dict:
    """Load model evaluation metrics and configuration saved during training."""
    if not METADATA_PATH.exists():
        return {}
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 4. Justification Helper (Dynamic Explanation Based on Actual Ticket Features)
# ---------------------------------------------------------------------------
def build_prediction_factors(
    ticket_text: str,
    affected_users: int,
    affected_users_band: str,
    critical_system: bool,
    report_hour: int,
    matched_keywords: List[str],
    keyword_count: int,
) -> List[str]:
    """Generate clear, human-readable factors explaining why the ticket looks Urgent/High/Normal."""
    factors: List[str] = []

    if keyword_count > 0:
        kw_list = ", ".join(f"`{kw}`" for kw in matched_keywords)
        factors.append(
            f"**Urgency Keywords ({keyword_count} match{'es' if keyword_count != 1 else ''})**: "
            f"Detected {kw_list} in the ticket description."
        )
    else:
        factors.append(
            "**Urgency Keywords (0 matches)**: No critical outage or disruption keywords were found in the text."
        )

    if affected_users_band == "High":
        factors.append(
            f"**Affected Users — High Impact ({affected_users} users)**: "
            "More than 25 users are impacted, indicating a wide operational disruption."
        )
    elif affected_users_band == "Medium":
        factors.append(
            f"**Affected Users — Medium Impact ({affected_users} users)**: "
            "6 to 25 users are affected, suggesting a team or department-level issue."
        )
    else:
        factors.append(
            f"**Affected Users — Low Impact ({affected_users} user{'s' if affected_users != 1 else ''})**: "
            "1 to 5 users are affected, indicating an isolated or small-scope issue."
        )

    if critical_system:
        factors.append(
            "**Critical System Involved (Yes)**: A core business system is affected, increasing business risk."
        )
    else:
        factors.append(
            "**Critical System Involved (No)**: The issue does not involve a flagged mission-critical system."
        )

    is_off_hours = report_hour < 8 or report_hour >= 19
    hour_label = f"{report_hour:02d}:00"
    if is_off_hours:
        factors.append(
            f"**Report Hour ({hour_label} — Off-Hours)**: Reported outside standard business hours (08:00–18:59), "
            "which often signals unplanned incidents or automated alerts."
        )
    else:
        factors.append(
            f"**Report Hour ({hour_label} — Business Hours)**: Reported during standard working hours (08:00–18:59)."
        )

    return factors


def load_sample_ticket(text: str, users: int, critical: bool, hour: int) -> None:
    """Populate input widgets with a sample ticket via Streamlit session_state."""
    st.session_state["ticket_text"] = text
    st.session_state["affected_users"] = users
    st.session_state["critical_system"] = critical
    st.session_state["report_hour"] = hour


def initialize_session_state() -> None:
    """Set clean initial widget values on first page load."""
    defaults = {
        "ticket_text": "",
        "affected_users": 1,
        "critical_system": False,
        "report_hour": 10,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# 5. Main Streamlit Application
# ---------------------------------------------------------------------------
def main() -> None:
    initialize_session_state()

    # Load model & metadata early so any missing artifact errors are surfaced clearly
    try:
        model = load_trained_model()
        metadata = load_model_metadata()
    except Exception as exc:
        st.error(f"Failed to load trained model artifacts: {exc}")
        st.stop()

    best_model_name = metadata.get("best_model_name", type(model.named_steps["classifier"]).__name__)

    # -----------------------------------------------------------------------
    # Section 1: Dashboard Header
    # -----------------------------------------------------------------------
    st.title("🎫 IT Help Desk Ticket Priority Classifier")
    st.markdown(
        """
        An interactive Machine Learning decision-support tool that automatically classifies incoming
        IT support tickets into **Urgent**, **High**, or **Normal** priority based on ticket text,
        number of affected users, critical system involvement, and time of reporting.
        """
    )

    info_col1, info_col2, info_col3 = st.columns(3)
    with info_col1:
        st.metric("Models Evaluated", "Decision Tree & Random Forest")
    with info_col2:
        st.metric("Active Production Model", best_model_name)
    with info_col3:
        best_f1 = (
            metadata.get("metrics", {})
            .get(best_model_name, {})
            .get("Macro F1-Score")
        )
        st.metric("Test Macro F1-Score", f"{best_f1:.4f}" if best_f1 is not None else "N/A")

    st.divider()

    # -----------------------------------------------------------------------
    # Section 2: Ticket Input Section
    # -----------------------------------------------------------------------
    st.subheader("📝 Enter Support Ticket Details")

    # Quick-fill sample buttons for convenient live demonstration
    st.caption("Try a sample ticket or type your own IT support issue below:")
    sample_col1, sample_col2, sample_col3, sample_col4 = st.columns([1, 1, 1, 1])
    with sample_col1:
        st.button(
            "Load Urgent Sample",
            width="stretch",
            on_click=load_sample_ticket,
            args=(
                "URGENT: Production Database is down and causing a complete outage. Users are unable to log in.",
                140,
                True,
                2,
            ),
        )
    with sample_col2:
        st.button(
            "Load High Sample",
            width="stretch",
            on_click=load_sample_ticket,
            args=(
                "ERP System is throwing a recurring error and upload workflows are blocked for our department.",
                18,
                True,
                11,
            ),
        )
    with sample_col3:
        st.button(
            "Load Normal Sample",
            width="stretch",
            on_click=load_sample_ticket,
            args=(
                "Office Printer on 2nd floor is slightly slow today; please inspect during routine maintenance.",
                1,
                False,
                14,
            ),
        )
    with sample_col4:
        st.button(
            "Clear Inputs",
            width="stretch",
            on_click=load_sample_ticket,
            args=("", 1, False, 10),
        )

    left_col, right_col = st.columns([1.4, 1.0], gap="large")

    with left_col:
        ticket_text = st.text_area(
            "IT Support Ticket Description",
            key="ticket_text",
            height=150,
            placeholder=(
                "Example: Payment Gateway is down and customers are getting a critical error..."
            ),
            help="Describe the issue clearly. Urgency keywords like down, outage, critical, error, or slow are analyzed automatically.",
        )

    with right_col:
        affected_users = st.number_input(
            "Number of Affected Users",
            min_value=1,
            max_value=10000,
            step=1,
            key="affected_users",
            help="Total number of employees or customers impacted by this issue.",
        )

        critical_system = st.toggle(
            "Critical System Involved?",
            key="critical_system",
            help="Enable if the ticket affects core infrastructure (e.g., Production DB, SSO, Payment Gateway, ERP, Core Network).",
        )

        report_hour = st.slider(
            "Report Hour (0–23)",
            min_value=0,
            max_value=23,
            key="report_hour",
            help="Hour of the day (24-hour format) when the ticket was reported.",
        )
        st.caption(f"Selected reporting time: **{report_hour:02d}:00** ({'Off-Hours' if report_hour < 8 or report_hour >= 19 else 'Business Hours'})")

    # -----------------------------------------------------------------------
    # Section 3: Predict Priority Button
    # -----------------------------------------------------------------------
    predict_clicked = st.button("🔍 Predict Priority", type="primary", width="stretch")

    if predict_clicked:
        cleaned_text = ticket_text.strip() if isinstance(ticket_text, str) else ""

        # Validate inputs before running inference
        if not cleaned_text:
            st.error("Please enter a valid IT support ticket description before predicting priority.")
            st.stop()

        if affected_users < 1 or not (0 <= report_hour <= 23):
            st.error("Invalid numeric input: affected users must be >= 1 and report hour must be between 0 and 23.")
            st.stop()

        # Build input DataFrame matching training schema
        raw_input_df = pd.DataFrame(
            [
                {
                    "ticket_text": cleaned_text,
                    "affected_users": int(affected_users),
                    "critical_system": 1 if critical_system else 0,
                    "report_hour": int(report_hour),
                }
            ]
        )

        # Apply the exact same deterministic feature engineering used in training
        engineered_df = engineer_features(raw_input_df)
        model_input = engineered_df[FEATURE_COLUMNS]

        # Run prediction using the loaded Scikit-learn Pipeline (includes OneHotEncoder + Classifier)
        predicted_priority = str(model.predict(model_input)[0])
        probabilities = model.predict_proba(model_input)[0]
        class_probs = {str(cls): float(prob) for cls, prob in zip(model.classes_, probabilities)}

        urgency_keyword_count = int(engineered_df["urgency_keyword_count"].iloc[0])
        affected_users_band = str(engineered_df["affected_users_band"].iloc[0])
        matched_keywords = find_matched_keywords(cleaned_text)

        st.divider()

        # -------------------------------------------------------------------
        # Section 4 & 5: Prediction Results & Urgent Ticket Warning
        # -------------------------------------------------------------------
        st.subheader("📊 Prediction Results")

        # Urgent / High / Normal Alert Messages
        if predicted_priority == "Urgent":
            st.warning(
                "🚨 **URGENT TICKET!** Immediate attention is recommended. "
                "Please escalate this ticket to the IT support team."
            )
            badge_class = "priority-urgent"
            badge_icon = "🔴"
        elif predicted_priority == "High":
            st.info(
                "🟠 **High Priority Ticket.** Prioritize this issue ahead of the standard queue "
                "and assign an IT engineer promptly."
            )
            badge_class = "priority-high"
            badge_icon = "🟠"
        else:
            st.success(
                "🟢 **Normal Priority Ticket.** Handle through the standard IT help desk workflow."
            )
            badge_class = "priority-normal"
            badge_icon = "🟢"

        res_col1, res_col2 = st.columns([1, 1.3], gap="large")

        with res_col1:
            st.markdown(
                f'<div class="priority-badge {badge_class}">'
                f"{badge_icon} Predicted Priority: {predicted_priority.upper()}"
                f"</div>",
                unsafe_allow_html=True,
            )

            st.markdown("**Model Confidence by Class:**")
            for cls_name in ["Urgent", "High", "Normal"]:
                prob_val = class_probs.get(cls_name, 0.0)
                st.progress(prob_val, text=f"{cls_name}: {prob_val:.1%}")

        with res_col2:
            # Key extracted feature metrics
            m1, m2 = st.columns(2)
            m1.metric("Urgency Keyword Count", urgency_keyword_count)
            m2.metric("Affected Users Category", f"{affected_users_band} ({int(affected_users)})")

            m3, m4 = st.columns(2)
            m3.metric("Critical System Status", "Yes (1)" if critical_system else "No (0)")
            m4.metric("Reported Hour", f"{int(report_hour):02d}:00")

            # Supporting explanation factors
            st.markdown("**Factors Supporting This Prediction:**")
            factors = build_prediction_factors(
                ticket_text=cleaned_text,
                affected_users=int(affected_users),
                affected_users_band=affected_users_band,
                critical_system=bool(critical_system),
                report_hour=int(report_hour),
                matched_keywords=matched_keywords,
                keyword_count=urgency_keyword_count,
            )
            factors_md = "\n".join(f"- {factor}" for factor in factors)
            st.markdown(f'<div class="factor-box">\n\n{factors_md}\n\n</div>', unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # Section 6: Additional Information
    # -----------------------------------------------------------------------
    st.divider()
    with st.expander("ℹ️ Model Details, Evaluation Comparison & Usage Disclaimer", expanded=True):
        tab_comp, tab_how = st.tabs(["Model Comparison Results", "How the Classifier Works"])

        with tab_comp:
            st.markdown(f"**Selected Production Model:** `{best_model_name}`")
            metrics_dict = metadata.get("metrics", {})
            if metrics_dict:
                comparison_rows = []
                for model_label, scores in metrics_dict.items():
                    row = {"Model": model_label}
                    row.update(scores)
                    comparison_rows.append(row)
                comparison_df = pd.DataFrame(comparison_rows)
                st.dataframe(comparison_df, width="stretch", hide_index=True)
            else:
                st.write("Model evaluation metrics file (`models/model_metadata.json`) not found.")

            st.caption(
                "Models were trained on a stratified 80/20 split of 1,200 IT help desk tickets (`random_state=42`) "
                "and compared using **Macro F1-score** so Urgent, High, and Normal classes are weighted equally."
            )

        with tab_how:
            st.markdown(
                f"""
                1. **Feature Engineering (`models/feature_engineering.py`)**:
                   - Counts occurrences of {len(URGENCY_KEYWORDS)} urgency keywords (`{", ".join(URGENCY_KEYWORDS)}`) in the ticket description.
                   - Maps `affected_users` into `affected_users_band`: **Low** (1–5), **Medium** (6–25), or **High** (>25).
                   - Combines these with `critical_system` (`0`/`1`) and `report_hour` (`0`–`23`).
                2. **Preprocessing & Classification (`models/best_priority_model.joblib`)**:
                   - A Scikit-learn `Pipeline` encodes `affected_users_band` using the `OneHotEncoder` fitted strictly on training data and passes all features to `{best_model_name}`.
                3. **Consistent Training & Inference**:
                   - Both the Jupyter Notebook and this Streamlit app execute the exact same feature engineering and preprocessing pipeline.
                """
            )

        st.info(
            "**Disclaimer:** Priority predictions are **decision-support recommendations** generated by a "
            "Machine Learning model trained on synthetic IT ticket data. Final triage and escalation decisions "
            "should always be reviewed by IT support staff."
        )


if __name__ == "__main__":
    main()
