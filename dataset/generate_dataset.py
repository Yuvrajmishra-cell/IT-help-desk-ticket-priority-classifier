"""
Synthetic IT Help Desk Ticket Dataset Generator
----------------------------------------------
Generates ~1,200 realistic IT support tickets for supervised classification
into three priority levels: Urgent, High, and Normal.

Fixed random seed (42) ensures the dataset is 100% reproducible.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Reproducibility & Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_TICKETS = 1200
OUTPUT_PATH = Path(__file__).resolve().parent / "helpdesk_tickets.csv"

random.seed(RANDOM_SEED)
rng = np.random.default_rng(RANDOM_SEED)

# Realistic IT systems grouped by business criticality
CRITICAL_SYSTEMS = [
    "Production Database",
    "Payment Gateway",
    "Authentication Server (SSO)",
    "Core Network Router",
    "Email Exchange Server",
    "ERP System",
    "VPN Concentrator",
    "Cloud API Gateway",
    "Payroll Server",
    "Customer Portal",
]

NON_CRITICAL_SYSTEMS = [
    "Office Printer",
    "Conference Room Projector",
    "HR Leave Portal",
    "Internal Wiki",
    "Shared Network Drive",
    "Employee Badge Reader",
    "Test Environment",
    "Desktop Monitor",
    "Team Chat Plugin",
    "Training Portal",
]

# Templates per scenario so all required urgency keywords appear naturally:
# down, urgent, critical, failure, outage, unable, blocked, error, not working, slow
SEVERE_TEMPLATES = [
    "URGENT: {system} is completely down, causing a full outage for the team.",
    "Critical failure on {system}; users are unable to log in and workflows are blocked.",
    "{system} outage detected. Production operations are down and require urgent action.",
    "Critical error on {system}: service not working and multiple teams are blocked.",
    "Major {system} failure reported; all connections are down and staff are unable to proceed.",
    "Urgent outage on {system}. System is down with repeated server failure alerts.",
]

MODERATE_TEMPLATES = [
    "{system} is throwing an error and some users are unable to save their work.",
    "Reporting slow performance and intermittent error messages on {system}.",
    "{system} is not working properly; department workflow is partially blocked.",
    "Need assistance: {system} has a recurring error and upload tasks are blocked.",
    "Users experiencing slow response and sync failure on {system} since morning.",
    "Urgent help needed: {system} is not working for several team members.",
    "Several employees are experiencing repeated errors while accessing {system}; work is delayed.",
    "Department users are seeing frequent errors on {system} during peak hours.",
]

ROUTINE_TEMPLATES = [
    "{system} is running a bit slow today; please check when convenient.",
    "Minor error on {system} when exporting a weekly summary report.",
    "Single user unable to access {system} after password update.",
    "{system} is not working on my workstation; requesting standard troubleshooting.",
    "Requesting software installation and access setup for {system}.",
    "Need routine maintenance check for {system}; display settings keep resetting.",
    "How do I configure email notifications in {system}? Looking for guidance.",
]

BORDERLINE_TEMPLATES = [
    # User exaggerates a minor single-user issue with strong keywords
    ("exaggerated_minor", "URGENT critical issue: {system} is slow and not working on my desk!"),
    ("exaggerated_minor", "Urgent! Unable to print slides from {system}, workflow blocked."),
    # Non-critical system impacting many users at once
    ("wide_non_critical", "{system} is down across the floor; many employees are blocked and unable to work."),
    ("wide_non_critical", "Major slowdown on {system}; 40+ staff seeing error and slow loading."),
    # Critical system affecting only 1-2 users
    ("narrow_critical", "Getting a permission error on {system}; unable to open my dashboard."),
    ("narrow_critical", "{system} feels slow for my account today, occasional timeout error."),
    # Ambiguous moderate failure on critical vs non-critical system
    ("ambiguous_failure", "Intermittent failure on {system} causing delayed sync and error popups."),
]

# Keyword weights used to assign realistic ground-truth labels
KEYWORD_WEIGHTS = {
    "outage": 2.0,
    "down": 1.8,
    "critical": 1.6,
    "failure": 1.5,
    "urgent": 1.2,
    "blocked": 1.1,
    "unable": 0.9,
    "not working": 0.8,
    "error": 0.7,
    "slow": 0.4,
}


def compute_keyword_score(text: str) -> float:
    """Calculate a severity contribution based on urgency keywords in ticket text."""
    text_lower = text.lower()
    score = 0.0
    for keyword, weight in KEYWORD_WEIGHTS.items():
        if keyword in text_lower:
            score += weight
    return score


def assign_priority(
    ticket_text: str,
    affected_users: int,
    critical_system: int,
    report_hour: int,
) -> str:
    """
    Assign Urgent, High, or Normal priority using realistic domain rules
    plus slight random variation to create natural borderline cases.
    """
    score = 0.0

    # 1. Critical infrastructure carries strong weight
    if critical_system == 1:
        score += 2.6

    # 2. Impacted user count scales priority (team/department outages carry strong weight)
    if affected_users >= 75:
        score += 3.3
    elif affected_users >= 26:
        score += 2.8
    elif affected_users >= 10:
        score += 2.5
    elif affected_users >= 6:
        score += 1.8
    elif affected_users >= 3:
        score += 0.6

    # 3. Off-hours tickets on critical or multi-user systems often indicate incidents
    is_off_hours = report_hour < 8 or report_hour >= 19
    if is_off_hours and (critical_system == 1 or affected_users >= 15):
        score += 0.8
    elif is_off_hours:
        score += 0.2

    # 4. Urgency cues from the ticket description (capped so exaggeration alone doesn't dominate)
    keyword_score = min(compute_keyword_score(ticket_text), 4.5)
    score += keyword_score

    # 5. Add small Gaussian noise to reflect real-world human triage variation
    score += float(rng.normal(loc=0.0, scale=0.55))

    if score >= 6.4:
        return "Urgent"
    elif score >= 3.0:
        return "High"
    else:
        return "Normal"


def generate_single_ticket(index: int) -> dict:
    """Create one synthetic IT help desk ticket record."""
    ticket_id = f"TKT-{1000 + index}"

    # Sample scenario type to ensure balanced coverage + realistic borderline cases
    scenario = rng.choice(
        ["severe", "moderate", "routine", "borderline"],
        p=[0.22, 0.33, 0.35, 0.10],
    )

    if scenario == "severe":
        critical_system = int(rng.choice([1, 0], p=[0.90, 0.10]))
        affected_users = int(rng.integers(20, 251))
        report_hour = int(rng.integers(0, 24))
        system = random.choice(CRITICAL_SYSTEMS if critical_system == 1 else NON_CRITICAL_SYSTEMS)
        ticket_text = random.choice(SEVERE_TEMPLATES).format(system=system)

    elif scenario == "moderate":
        critical_system = int(rng.choice([1, 0], p=[0.40, 0.60]))
        affected_users = int(rng.integers(3, 45))
        # Mostly business hours with occasional evening/morning issues
        if rng.random() < 0.78:
            report_hour = int(rng.integers(8, 19))
        else:
            report_hour = int(rng.integers(0, 24))
        system = random.choice(CRITICAL_SYSTEMS if critical_system == 1 else NON_CRITICAL_SYSTEMS)
        ticket_text = random.choice(MODERATE_TEMPLATES).format(system=system)

    elif scenario == "routine":
        critical_system = int(rng.choice([0, 1], p=[0.92, 0.08]))
        affected_users = int(rng.choice([1, 1, 1, 2, 3, 4]))
        # Almost always submitted during standard office hours
        if rng.random() < 0.88:
            report_hour = int(rng.integers(9, 18))
        else:
            report_hour = int(rng.integers(0, 24))
        system = random.choice(CRITICAL_SYSTEMS if critical_system == 1 else NON_CRITICAL_SYSTEMS)
        ticket_text = random.choice(ROUTINE_TEMPLATES).format(system=system)

    else:  # borderline
        b_type, template = random.choice(BORDERLINE_TEMPLATES)
        if b_type == "exaggerated_minor":
            critical_system = 0
            affected_users = int(rng.choice([1, 1, 2]))
            report_hour = int(rng.integers(9, 18))
            system = random.choice(NON_CRITICAL_SYSTEMS)
        elif b_type == "wide_non_critical":
            critical_system = 0
            affected_users = int(rng.integers(30, 120))
            report_hour = int(rng.integers(8, 20))
            system = random.choice(NON_CRITICAL_SYSTEMS)
        elif b_type == "narrow_critical":
            critical_system = 1
            affected_users = int(rng.choice([1, 2]))
            report_hour = int(rng.integers(7, 22))
            system = random.choice(CRITICAL_SYSTEMS)
        else:  # ambiguous_failure
            critical_system = int(rng.choice([0, 1], p=[0.5, 0.5]))
            affected_users = int(rng.integers(5, 30))
            report_hour = int(rng.integers(0, 24))
            system = random.choice(CRITICAL_SYSTEMS if critical_system == 1 else NON_CRITICAL_SYSTEMS)

        ticket_text = template.format(system=system)

    priority = assign_priority(
        ticket_text=ticket_text,
        affected_users=affected_users,
        critical_system=critical_system,
        report_hour=report_hour,
    )

    return {
        "ticket_id": ticket_id,
        "ticket_text": ticket_text,
        "affected_users": affected_users,
        "critical_system": critical_system,
        "report_hour": report_hour,
        "priority": priority,
    }


def main() -> None:
    # Generate all records
    records = [generate_single_ticket(i) for i in range(1, N_TICKETS + 1)]
    df = pd.DataFrame(records)

    # Shuffle rows while keeping deterministic order (reproducible with seed 42)
    df = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    # Sanity check: ensure no duplicate ticket IDs
    assert df["ticket_id"].is_unique, "Duplicate ticket_id values found!"

    # Save dataset to CSV
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Dataset successfully saved to: {OUTPUT_PATH}\n")

    # -----------------------------------------------------------------------
    # Dataset Summary & Verification Output
    # -----------------------------------------------------------------------
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    pd.set_option("display.max_colwidth", 75)

    print("1. First Five Rows:")
    print(df.head(), "\n")

    print("2. Dataset Shape (rows, columns):")
    print(df.shape, "\n")

    print("3. Column Names:")
    print(df.columns.tolist(), "\n")

    print("4. Missing Values per Column:")
    print(df.isnull().sum(), "\n")

    print("5. Priority Class Distribution:")
    dist = pd.DataFrame({
        "Count": df["priority"].value_counts(),
        "Percentage (%)": (df["priority"].value_counts(normalize=True) * 100).round(2),
    })
    print(dist, "\n")

    print("6. Basic Statistical Information (Numeric Columns):")
    print(df.describe().round(2), "\n")

    print("7. Basic Statistical Information (All Columns):")
    print(df.describe(include="all").round(2), "\n")


if __name__ == "__main__":
    main()
