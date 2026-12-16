"""Phase II ? Institutional Validation Program (read-only health & weekly summary).

Does not alter ranking, scoring, weights, or portfolio decisions. Reads the
frozen baseline logs and git history to report empirical validation health.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import pandas as pd

FROZEN_BASELINE_COMMIT = "a2201c5"
FROZEN_MODEL_FILES = [
    "src/institutional_income_platform.py",
    "src/statistical_risk.py",
]
TARGET_OBSERVATION_DAYS = 120

def count_model_changes_since_freeze(baseline_commit: str = FROZEN_BASELINE_COMMIT) -> int:
    """Counts git commits modifying frozen scoring/risk files since baseline freeze."""
    try:
        out = subprocess.check_output(
            ["git", "rev-list", "--count", f"{baseline_commit}..HEAD", "--", *FROZEN_MODEL_FILES],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return int(out) if out.isdigit() else 0
    except Exception:
        return 0

def build_model_health_summary(
    paper_csv: str = "paper_portfolio_log.csv",
    wallet_csv: str = "wallet_payout_audit_log.csv",
    target_days: int = TARGET_OBSERVATION_DAYS,
) -> pd.DataFrame:
    """Builds the read-only Model Health table for the 90-120 day validation window."""
    pp = Path(paper_csv)
    wp = Path(wallet_csv)

    if pp.exists() and pp.stat().st_size > 0:
        pdf = pd.read_csv(pp)
        obs_days = int(pdf["Log_Date"].astype(str).nunique()) if "Log_Date" in pdf.columns else 0
        recs_logged = int(len(pdf))
        dup_ids = int(pdf["Rec_ID"].duplicated().sum()) if "Rec_ID" in pdf.columns else 0
        pass_rate = (
            round(float((pdf["Decision_Status"].astype(str) == "PASS").mean() * 100.0), 2)
            if "Decision_Status" in pdf.columns and len(pdf) > 0
            else 0.0
        )
        missing_events = int(
            pdf[["Entry_Price_USD", "Latest_Price_USD", "Expected_Div_30D_AfterTax_USD"]]
            .isna()
            .sum()
            .sum()
        )
    else:
        obs_days, recs_logged, dup_ids, pass_rate, missing_events = 0, 0, 0, 0.0, 0

    if wp.exists() and wp.stat().st_size > 0:
        wdf = pd.read_csv(wp)
        recon_errors = int((wdf["Status"].astype(str) != "MATCH").sum()) if "Status" in wdf.columns else 0
    else:
        recon_errors = 0

    model_changes = count_model_changes_since_freeze()

    rows = [
        {"Metric": "Observation Days Completed", "Status": f"{obs_days} / {target_days}"},
        {"Metric": "Recommendations Logged", "Status": str(recs_logged)},
        {"Metric": "Duplicate Rec_ID Events", "Status": str(dup_ids)},
        {"Metric": "Governance Pass Rate", "Status": f"{pass_rate:.2f}%"},
        {"Metric": "Missing Data Events", "Status": str(missing_events)},
        {"Metric": "Broker Reconciliation Errors", "Status": str(recon_errors)},
        {"Metric": "Model Changes During Validation", "Status": str(model_changes)},
    ]
    return pd.DataFrame(rows)

def format_weekly_validation_report(
    week_label: str = "Week 1 Validation Summary",
    paper_csv: str = "paper_portfolio_log.csv",
    wallet_csv: str = "wallet_payout_audit_log.csv",
) -> str:
    """Formats a plain-text one-page weekly validation report (observation only)."""
    summary = build_model_health_summary(paper_csv=paper_csv, wallet_csv=wallet_csv)
    lines = [
        week_label,
        "=" * len(week_label),
        f"Frozen Baseline Commit: {FROZEN_BASELINE_COMMIT}",
    ]
    for _, r in summary.iterrows():
        lines.append(f"{r['Metric']:<34}: {r['Status']}")
    return chr(10).join(lines)
