"""
Shared Feature Engineering Logic for IT Help Desk Priority Classification
-------------------------------------------------------------------------
This module is the single source of truth used by BOTH:
1. The Jupyter Notebook during model training and evaluation.
2. The Streamlit web application during live ticket prediction.

Keeping this logic in one place prevents train-serving skew.
"""

import re
from typing import List

import pandas as pd

# Predefined urgency keywords searched in ticket descriptions
URGENCY_KEYWORDS: List[str] = [
    "down",
    "urgent",
    "critical",
    "failure",
    "outage",
    "unable",
    "blocked",
    "error",
    "not working",
    "slow",
]

# Feature lists shared across training, preprocessing, and inference
FEATURE_COLUMNS: List[str] = [
    "urgency_keyword_count",
    "affected_users",
    "affected_users_band",
    "critical_system",
    "report_hour",
]
CATEGORICAL_FEATURES: List[str] = ["affected_users_band"]
NUMERIC_FEATURES: List[str] = [
    "urgency_keyword_count",
    "affected_users",
    "critical_system",
    "report_hour",
]
PRIORITY_ORDER: List[str] = ["Normal", "High", "Urgent"]


PLURALIZABLE_KEYWORDS = {"failure", "outage", "error"}


def _keyword_pattern(keyword: str) -> str:
    """Build a word-boundary regex for a keyword, allowing common plural forms."""
    suffix = "s?" if keyword in PLURALIZABLE_KEYWORDS else ""
    return r"\b" + re.escape(keyword) + suffix + r"\b"


def find_matched_keywords(text: str) -> List[str]:
    """Return the list of urgency keywords matched in a ticket description."""
    if not isinstance(text, str):
        return []
    text_lower = text.lower()
    matched: List[str] = []
    for keyword in URGENCY_KEYWORDS:
        if re.search(_keyword_pattern(keyword), text_lower):
            matched.append(keyword)
    return matched


def count_urgency_keywords(text: str) -> int:
    """Count total occurrences of urgency keywords in a ticket description."""
    if not isinstance(text, str):
        return 0
    text_lower = text.lower()
    total_matches = 0
    for keyword in URGENCY_KEYWORDS:
        # Word boundaries ensure partial words do not cause false matches
        total_matches += len(re.findall(_keyword_pattern(keyword), text_lower))
    return total_matches


def categorize_affected_users(user_count: int) -> str:
    """Group affected_users into Low (1-5), Medium (6-25), or High (>25) bands."""
    if user_count <= 5:
        return "Low"
    elif user_count <= 25:
        return "Medium"
    else:
        return "High"


def engineer_features(input_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply identical deterministic feature engineering for training and inference.

    Expected input columns:
    - ticket_text (str)
    - affected_users (int)
    - critical_system (int: 0 or 1)
    - report_hour (int: 0 to 23)
    """
    engineered = input_df.copy()
    engineered["urgency_keyword_count"] = engineered["ticket_text"].apply(count_urgency_keywords)
    engineered["affected_users_band"] = engineered["affected_users"].apply(categorize_affected_users)
    return engineered
