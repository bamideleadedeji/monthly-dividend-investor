"""Strict live-data verification and broker cent-settlement math.

Zero fabricated fallbacks: any metric unavailable from live market/distribution
history is returned as None / NaN and flagged explicitly in Data_Provenance.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import numpy as np
import pandas as pd

US_W8BEN_TAX_RATE = 0.30


def settle_broker_dividend_usd(gross_usd: float, tax_rate: float = US_W8BEN_TAX_RATE) -> dict[str, float]:
    """Models US broker fractional dividend withholding with 1-cent floor truncation.

    Example: $0.02 gross at 30% withholding = $0.014 exact -> $0.01 settled wallet credit.
    """
    gross_cents = math.floor(max(0.0, float(gross_usd)) * 100.0 + 1e-9) / 100.0
    exact_net = gross_cents * (1.0 - tax_rate)
    settled_net = math.floor(exact_net * 100.0 + 1e-9) / 100.0
    eff_drag_pct = ((gross_cents - settled_net) / gross_cents * 100.0) if gross_cents > 0 else 0.0
    return {
        "gross_credited_usd": round(gross_cents, 2),
        "exact_after_tax_usd": round(exact_net, 4),
        "settled_wallet_usd": round(settled_net, 2),
        "rounding_loss_usd": round(exact_net - settled_net, 4),
        "effective_withholding_pct": round(eff_drag_pct, 2),
    }


def fetch_verified_ticker_audit(tickers: list[str]) -> pd.DataFrame:
    """Fetches real prices, 365-day cash distributions, 1Y volatility, and beta vs SPY.

    Leaves unavailable fields as NaN rather than substituting static assumptions.
    """
    import yfinance as yf

    now_utc = datetime.now(timezone.utc)
    cutoff_365d = pd.Timestamp(now_utc - timedelta(days=365))

    spy_ret = pd.Series(dtype=float)
    try:
        spy_hist = yf.Ticker("SPY").history(period="1y", auto_adjust=True)
        if not spy_hist.empty:
            spy_ret = spy_hist["Close"].pct_change().dropna()
            spy_ret.index = pd.to_datetime(spy_ret.index).tz_localize(None)
    except Exception:
        pass

    rows = []
    for raw_tkr in tickers:
        tkr = str(raw_tkr).strip().upper()
        price = np.nan
        ttm_div = np.nan
        gross_yield = np.nan
        after_tax_yield = np.nan
        payout_count = 0
        ann_vol = np.nan
        beta_spy = np.nan
        payout_ratio = np.nan
        status_parts: list[str] = []

        try:
            tk = yf.Ticker(tkr)
            hist = tk.history(period="1y", auto_adjust=False)
            if not hist.empty and "Close" in hist.columns:
                closes = hist["Close"].dropna()
                if not closes.empty:
                    price = round(float(closes.iloc[-1]), 4)
                    status_parts.append("LIVE_PRICE")
                rets = closes.pct_change().dropna()
                if len(rets) >= 30:
                    ann_vol = round(float(rets.std(ddof=1) * math.sqrt(252) * 100.0), 2)
                    status_parts.append("REALIZED_VOL_1Y")
                if not spy_ret.empty and len(rets) >= 30:
                    r_clean = rets.copy()
                    r_clean.index = pd.to_datetime(r_clean.index).tz_localize(None)
                    aligned = pd.concat([r_clean, spy_ret], axis=1, join="inner").dropna()
                    if len(aligned) >= 30 and float(aligned.iloc[:, 1].var(ddof=1)) > 0:
                        cov = float(aligned.iloc[:, 0].cov(aligned.iloc[:, 1]))
                        var_m = float(aligned.iloc[:, 1].var(ddof=1))
                        beta_spy = round(cov / var_m, 2)
                        status_parts.append("REALIZED_BETA_1Y")

            divs = tk.dividends
            if divs is not None and not divs.empty:
                div_idx = pd.to_datetime(divs.index)
                if div_idx.tz is None:
                    div_idx = div_idx.tz_localize("UTC")
                else:
                    div_idx = div_idx.tz_convert("UTC")
                divs_utc = pd.Series(divs.values, index=div_idx)
                recent = divs_utc[divs_utc.index >= cutoff_365d]
                payout_count = int(len(recent))
                ttm_div = round(float(recent.sum()), 4)
                status_parts.append(f"LIVE_DIVS_365D({payout_count})")
                if pd.notna(price) and price > 0:
                    gross_yield = round((ttm_div / price) * 100.0, 2)
                    after_tax_yield = round(gross_yield * (1.0 - US_W8BEN_TAX_RATE), 2)

            try:
                info = tk.info or {}
                pr = info.get("payoutRatio")
                if pr is not None and isinstance(pr, (int, float)) and pr >= 0:
                    payout_ratio = round(float(pr) * 100.0, 2)
                    status_parts.append("REPORTED_PAYOUT_RATIO")
            except Exception:
                pass
        except Exception as exc:
            status_parts.append(f"FETCH_ERROR:{type(exc).__name__}")

        rows.append({
            "Ticker": tkr,
            "Live_Price_USD": price,
            "TTM_Cash_Div_USD": ttm_div,
            "Payouts_365D": payout_count,
            "Trailing_Gross_Yield_Pct": gross_yield,
            "Trailing_AfterTax_Yield_Pct": after_tax_yield,
            "Reported_Payout_Ratio_Pct": payout_ratio,
            "Realized_Vol_1Y_Pct": ann_vol,
            "Realized_Beta_SPY": beta_spy,
            "Data_Provenance": " | ".join(status_parts) if status_parts else "UNVERIFIED",
        })
    return pd.DataFrame(rows)
WALLET_PAYOUT_LOG_CSV = "wallet_payout_audit_log.csv"


def record_wallet_payout_reconciliation(
    pay_date: str,
    broker: str,
    ticker: str,
    gross_usd: float,
    actual_wallet_usd: float,
    tax_rate: float = US_W8BEN_TAX_RATE,
    log_csv: str = WALLET_PAYOUT_LOG_CSV,
) -> pd.DataFrame:
    """Appends a broker dividend credit to CSV and checks cent-level variance vs. model."""
    calc = settle_broker_dividend_usd(gross_usd, tax_rate=tax_rate)
    actual_clean = round(float(actual_wallet_usd), 2)
    variance = round(actual_clean - calc["settled_wallet_usd"], 2)
    row = {
        "Pay_Date": str(pay_date).strip(),
        "Broker": str(broker).strip(),
        "Ticker": str(ticker).strip().upper(),
        "Gross_Credited_USD": calc["gross_credited_usd"],
        "Exact_AfterTax_USD": calc["exact_after_tax_usd"],
        "Model_Settled_USD": calc["settled_wallet_usd"],
        "Actual_Wallet_USD": actual_clean,
        "Variance_USD": variance,
        "Effective_Withholding_Pct": calc["effective_withholding_pct"],
        "Status": "MATCH" if abs(variance) < 1e-6 else "VARIANCE",
    }
    lp = Path(log_csv)
    if lp.exists():
        df = pd.read_csv(lp)
    else:
        df = pd.DataFrame(columns=list(row.keys()))
    dup = (
        (df["Pay_Date"].astype(str) == row["Pay_Date"])
        & (df["Broker"].astype(str) == row["Broker"])
        & (df["Ticker"].astype(str) == row["Ticker"])
        & (pd.to_numeric(df["Gross_Credited_USD"], errors="coerce") == row["Gross_Credited_USD"])
    )
    if not dup.any():
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_csv(lp, index=False)
    return df
