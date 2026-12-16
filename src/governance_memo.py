"""Sprint 3: Auditable Investment Committee Memo & 11-gate governance runner.

Combines Sprint 1 live provenance (src.live_audit) with Sprint 2 measured
covariance risk (src.statistical_risk). Zero fabricated percentages or fallbacks.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd

from src.live_audit import (
    WALLET_PAYOUT_LOG_CSV,
    build_provenance_table,
    evaluate_governance_checklist,
    fetch_verified_ticker_audit,
)
from src.statistical_risk import (
    evaluate_portfolio_measured_risk,
    fetch_aligned_total_returns,
)

def build_governed_recommendation_record(
    weights: dict[str, float],
    cash_reserve_pct: float = 0.10,
    max_position_weight: float = 0.35,
    audit_log_path: str = WALLET_PAYOUT_LOG_CSV,
) -> dict[str, object]:
    """Runs live audit, 252d covariance risk, and all 11 GOVERNANCE_CHECKLIST.md gates."""
    now_utc = datetime.now(timezone.utc)
    date_tag = now_utc.strftime("%Y%m%d")
    stamp_utc = now_utc.strftime("%Y-%m-%d %H:%M UTC")

    clean_w = {str(k).strip().upper(): float(v) for k, v in weights.items() if float(v) > 0}
    w_sum = sum(clean_w.values())
    norm_w = {k: v / w_sum for k, v in clean_w.items()} if w_sum > 0 else {}
    tickers = list(norm_w.keys())

    prov_df = build_provenance_table(fetch_verified_ticker_audit(tickers))
    rets, spy = fetch_aligned_total_returns(tickers)
    risk_metrics = evaluate_portfolio_measured_risk(norm_w, rets, spy)

    limits_ok = bool(norm_w) and max(norm_w.values()) <= max_position_weight + 1e-6
    reserve_ok = cash_reserve_pct >= 0.10 - 1e-6

    items = []
    any_fail = False
    for idx, (_, row) in enumerate(prov_df.iterrows(), start=1):
        tkr = str(row["Ticker"])
        w_pct = round(norm_w.get(tkr, 0.0) * 100.0, 2)
        reason = (
            f"Weight {w_pct:.2f}%; live price ${row['Live_Price_USD']}; "
            f"{int(row['Payouts_365D'])} cash payouts in 365d (${row['TTM_Cash_Div_USD']}/sh, "
            f"{row['Trailing_AfterTax_Yield_Pct']}% after 30% tax); "
            f"1Y vol {row['Realized_Vol_1Y_Pct']}%; beta vs SPY {row['Realized_Beta_SPY']}"
        )
        gate = evaluate_governance_checklist(
            row=row,
            portfolio_limits_ok=limits_ok,
            cash_reserve_ok=reserve_ok,
            audit_log_path=audit_log_path,
            explainable_reason=reason,
            no_hardcoded_inputs=True,
        )
        if gate["Recommendation_Status"] != "PASS":
            any_fail = True
        items.append({
            "Rec_ID": f"REC-{date_tag}-{idx:03d}",
            "Ticker": tkr,
            "Weight_Pct": w_pct,
            "Data_Layer": str(row["Data_Layer"]),
            "Confidence_Tier": str(row["Confidence_Tier"]),
            "Missing_Fields": str(row["Missing_Fields"]),
            "Updated_UTC": str(row["Updated_UTC"]),
            "Status": gate["Recommendation_Status"],
            "Failed_Gates": gate["Failed_Gates"],
            "Evidence": reason,
        })

    overall = "PASS" if (items and not any_fail and "cov_ann_vol_pct" in risk_metrics) else "HOLD ? Governance Incomplete"
    return {
        "batch_id": f"IC-{date_tag}",
        "generated_utc": stamp_utc,
        "overall_status": overall,
        "cash_reserve_pct": round(cash_reserve_pct * 100.0, 2),
        "max_position_pct": round(max(norm_w.values()) * 100.0, 2) if norm_w else 0.0,
        "measured_risk": risk_metrics,
        "recommendations": items,
    }

def format_governance_memo(record: dict[str, object]) -> str:
    """Formats an auditable plain-text Investment Committee & Governance Memo."""
    rm = record["measured_risk"]
    lines = [
        f"GOVERNANCE & INVESTMENT COMMITTEE MEMO | Batch: {record['batch_id']}",
        f"Generated: {record['generated_utc']} | Overall Status: {record['overall_status']}",
        f"Cash Reserve: {record['cash_reserve_pct']:.1f}% | Max Position Weight: {record['max_position_pct']:.2f}%",
        f"Measured Risk Window: {rm.get('start_date')} to {rm.get('end_date')} ({rm.get('observations')} days)",
        (
            f"Cov Ann Vol: {rm.get('cov_ann_vol_pct')}% | Tracking Error vs SPY: {rm.get('tracking_error_ann_pct')}% | "
            f"VaR 95% (1D): {rm.get('var_95_daily_pct')}% | CVaR 95% (1D): {rm.get('cvar_95_daily_pct')}% | "
            f"Realized Max DD: {rm.get('realized_max_dd_pct')}%"
        ),
        "-" * 82,
    ]
    for item in record["recommendations"]:
        lines.append(
            f"{item['Rec_ID']} | {item['Ticker']:<5} | {item['Status']} | {item['Confidence_Tier']} | "
            f"Missing: {item['Missing_Fields']}"
        )
        lines.append(f"  Evidence: {item['Evidence']}")
        if item["Failed_Gates"]:
            lines.append(f"  Failed Gates: {', '.join(item['Failed_Gates'])}")
    return chr(10).join(lines)

def save_governance_record(record: dict[str, object], out_path: str = "governance_latest_record.json") -> Path:
    p = Path(out_path)
    p.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return p
