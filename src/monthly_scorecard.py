"""Read-only 5-criterion scorecard across US monthly dividend payers.

Does not import or modify frozen Phase II baseline modules
(src/institutional_income_platform.py or src/statistical_risk.py).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf

from src.live_audit import (
    US_W8BEN_TAX_RATE,
    fetch_verified_ticker_audit,
    settle_broker_dividend_usd,
)

MONTHLY_CANDIDATES = ["JEPI", "JEPQ", "O", "MAIN", "LTC", "ADC", "DIVO"]

def build_five_criteria_scorecard(
    tickers: list[str] | None = None,
    allocation_usd: float = 30.0,
    tax_rate: float = US_W8BEN_TAX_RATE,
) -> pd.DataFrame:
    """Evaluates every ticker on the same 5 measured criteria with zero hidden weights."""
    tkrs = tickers or list(MONTHLY_CANDIDATES)
    audit_df = fetch_verified_ticker_audit(tkrs).set_index("Ticker")
    cutoff = pd.Timestamp(datetime.now(timezone.utc) - timedelta(days=365))

    rows = []
    for tkr in tkrs:
        if tkr not in audit_df.index:
            continue
        ar = audit_df.loc[tkr]
        px = ar["Live_Price_USD"]
        shares = (float(allocation_usd) / float(px)) if (pd.notna(px) and float(px) > 0) else np.nan

        settled_12m = np.nan
        spread_per_sh = np.nan
        try:
            divs = yf.Ticker(tkr).dividends.dropna()
            if not divs.empty:
                idx = pd.to_datetime(divs.index)
                idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
                recent = pd.Series(divs.values, index=idx)
                recent = recent[recent.index >= cutoff]
                if not recent.empty:
                    spread_per_sh = round(float(recent.max() - recent.min()), 4)
                    if pd.notna(shares):
                        settled_12m = round(
                            sum(
                                settle_broker_dividend_usd(float(d) * shares, tax_rate=tax_rate)["settled_wallet_usd"]
                                for d in recent.values
                            ),
                            2,
                        )
        except Exception:
            pass

        rows.append({
            "Ticker": tkr,
            "Live_Price_USD": ar["Live_Price_USD"],
            "Settled_12M_Cash_USD": settled_12m,
            "Payout_Spread_USD_Sh": spread_per_sh,
            "Realized_Vol_1Y_Pct": ar["Realized_Vol_1Y_Pct"],
            "Realized_Beta_SPY": ar["Realized_Beta_SPY"],
            "Payouts_365D": int(ar["Payouts_365D"]),
        })
    return pd.DataFrame(rows)
