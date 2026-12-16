"""Sprint 4: Append-only 90-120 day paper portfolio observation ledger.

Freezes model rules during empirical observation: records every governed
recommendation alongside live price, expected vs. actual after-tax dividend,
realized return, drawdown, and governance status without mid-trial tuning.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from src.governance_memo import build_governed_recommendation_record
from src.live_audit import US_W8BEN_TAX_RATE, fetch_verified_ticker_audit

PAPER_LOG_CSV = "paper_portfolio_log.csv"

LOG_COLUMNS = [
    "Log_Date",
    "Batch_ID",
    "Rec_ID",
    "Ticker",
    "Weight_Pct",
    "Entry_Price_USD",
    "Latest_Price_USD",
    "Expected_Div_30D_AfterTax_USD",
    "Actual_Div_Settled_USD",
    "Realized_Price_Return_Pct",
    "Peak_Price_USD",
    "Drawdown_Pct",
    "Decision_Status",
]

def record_paper_observation(
    weights: dict[str, float],
    cash_reserve_pct: float = 0.10,
    log_csv: str = PAPER_LOG_CSV,
) -> pd.DataFrame:
    """Appends today's governed snapshot (deduplicated by Log_Date + Ticker) and updates marks."""
    gov_rec = build_governed_recommendation_record(weights, cash_reserve_pct=cash_reserve_pct)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    tickers = [item["Ticker"] for item in gov_rec["recommendations"]]
    live_df = fetch_verified_ticker_audit(tickers).set_index("Ticker")

    lp = Path(log_csv)
    if lp.exists() and lp.stat().st_size > 0:
        ledger = pd.read_csv(lp)
    else:
        ledger = pd.DataFrame(columns=LOG_COLUMNS)

    existing_keys = set(zip(ledger["Log_Date"].astype(str), ledger["Ticker"].astype(str)))
    new_rows = []
    for item in gov_rec["recommendations"]:
        tkr = str(item["Ticker"])
        if (today_str, tkr) in existing_keys:
            continue
        if tkr not in live_df.index:
            continue
        lr = live_df.loc[tkr]
        px = float(lr["Live_Price_USD"]) if pd.notna(lr["Live_Price_USD"]) else np.nan
        ttm_div = float(lr["TTM_Cash_Div_USD"]) if pd.notna(lr["TTM_Cash_Div_USD"]) else np.nan
        exp_30d_net = (
            round((ttm_div / 12.0) * (1.0 - US_W8BEN_TAX_RATE), 4)
            if pd.notna(ttm_div)
            else np.nan
        )
        new_rows.append({
            "Log_Date": today_str,
            "Batch_ID": str(gov_rec["batch_id"]),
            "Rec_ID": str(item["Rec_ID"]),
            "Ticker": tkr,
            "Weight_Pct": float(item["Weight_Pct"]),
            "Entry_Price_USD": round(px, 4) if pd.notna(px) else np.nan,
            "Latest_Price_USD": round(px, 4) if pd.notna(px) else np.nan,
            "Expected_Div_30D_AfterTax_USD": exp_30d_net,
            "Actual_Div_Settled_USD": np.nan,
            "Realized_Price_Return_Pct": 0.0 if pd.notna(px) else np.nan,
            "Peak_Price_USD": round(px, 4) if pd.notna(px) else np.nan,
            "Drawdown_Pct": 0.0 if pd.notna(px) else np.nan,
            "Decision_Status": str(item["Status"]),
        })

    if new_rows:
        ledger = pd.concat([ledger, pd.DataFrame(new_rows)], ignore_index=True)

    # Mark existing open observations to latest live price without overwriting Entry_Price_USD
    for i, r in ledger.iterrows():
        tkr = str(r["Ticker"])
        if tkr not in live_df.index:
            continue
        px = live_df.loc[tkr]["Live_Price_USD"]
        entry_px = pd.to_numeric(r["Entry_Price_USD"], errors="coerce")
        peak_px = pd.to_numeric(r["Peak_Price_USD"], errors="coerce")
        if pd.notna(px) and pd.notna(entry_px) and float(entry_px) > 0:
            px_f = float(px)
            new_peak = max(float(peak_px) if pd.notna(peak_px) else px_f, px_f)
            ledger.at[i, "Latest_Price_USD"] = round(px_f, 4)
            ledger.at[i, "Peak_Price_USD"] = round(new_peak, 4)
            ledger.at[i, "Realized_Price_Return_Pct"] = round((px_f - float(entry_px)) / float(entry_px) * 100.0, 2)
            ledger.at[i, "Drawdown_Pct"] = round((px_f - new_peak) / new_peak * 100.0, 2)

    ledger.to_csv(lp, index=False)
    return ledger
