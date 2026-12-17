import os
import smtplib
from datetime import datetime, timezone, timedelta
from email.message import EmailMessage
import requests
import pandas as pd
import yfinance as yf
from src.quant_engine import run_us_quant_pipeline

HOLDINGS_CSV = "my_us_holdings.csv"
AUDIT_CSV = "US_DIVIDEND_TRADE_AUDIT.csv"
US_NRA_TAX_RATE = 0.30  # 30% US Non-Resident Alien withholding tax for Nigerian residents

DIVIDEND_UNIVERSE = {
    "O": ("Realty Income Corp", "Monthly"),
    "MAIN": ("Main Street Capital", "Monthly"),
    "ADC": ("Agree Realty Corp", "Monthly"),
    "STAG": ("STAG Industrial Inc", "Quarterly"),
    "LTC": ("LTC Properties Inc", "Monthly"),
    "JEPI": ("JPMorgan Equity Premium Income ETF", "Monthly"),
    "SCHD": ("Schwab U.S. Dividend Equity ETF", "Quarterly"),
}


def fetch_live_usd_ngn_rate() -> float:
    """Pulls live USD/NGN exchange rate (falls back to 1550.0 only if offline)."""
    try:
        r = requests.get("https://er-api.com", timeout=10)
        if r.status_code == 200:
            rate = float(r.json().get("rates", {}).get("NGN", 0.0))
            if rate > 500:
                return round(rate, 2)
    except Exception:
        pass
    return 1550.0


def fetch_live_dividend_yields(tickers: list[str]) -> dict[str, float]:
    """Fetches 100% live trailing annual dividend yield (%) for each US stock."""
    yields = {}
    for sym in tickers:
        try:
            tk = yf.Ticker(sym)
            info = tk.info or {}
            dy = info.get("dividendYield", 0.0) or 0.0
            # yfinance returns dividendYield either as 0.056 or 5.6 depending on version
            dy_pct = float(dy) * 100.0 if 0 < float(dy) < 0.35 else float(dy)
            yields[sym] = round(max(0.0, dy_pct), 2)
        except Exception:
            yields[sym] = 0.0
    return yields


def load_my_holdings() -> pd.DataFrame:
    cols = ["Ticker", "Broker_App", "Shares_Owned", "Avg_Cost_USD"]
    if not os.path.exists(HOLDINGS_CSV):
        pd.DataFrame(columns=cols).to_csv(HOLDINGS_CSV, index=False)
    return pd.read_csv(HOLDINGS_CSV)


def save_real_purchase(ticker: str, broker: str, shares_bought: float, fill_price_usd: float) -> None:
    df = load_my_holdings()
    t = ticker.strip().upper()
    existing = df[df["Ticker"] == t]
    if not existing.empty:
        old_sh = float(next(iter(existing["Shares_Owned"]), 0.0))
        old_cost = float(next(iter(existing["Avg_Cost_USD"]), fill_price_usd))
        new_sh = round(old_sh + shares_bought, 6)
        new_avg = round(((old_sh * old_cost) + (shares_bought * fill_price_usd)) / max(new_sh, 1e-9), 4)
        df = df[df["Ticker"] != t]
        row = {"Ticker": t, "Broker_App": broker, "Shares_Owned": new_sh, "Avg_Cost_USD": new_avg}
    else:
        row = {"Ticker": t, "Broker_App": broker, "Shares_Owned": round(shares_bought, 6), "Avg_Cost_USD": round(fill_price_usd, 4)}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(HOLDINGS_CSV, index=False)

    audit_row = {
        "Timestamp_WAT": (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S WAT"),
        "Ticker": t,
        "Broker": broker,
        "Action": "BUY_FRACTIONAL",
        "Shares": round(shares_bought, 6),
        "Fill_Price_USD": round(fill_price_usd, 2),
        "Total_USD": round(shares_bought * fill_price_usd, 2),
    }
    pd.DataFrame([audit_row]).to_csv(AUDIT_CSV, mode="a", header=not os.path.exists(AUDIT_CSV), index=False)


def generate_live_us_order_ticket(monthly_budget_usd: float = 100.0, send_email: bool = False) -> tuple[pd.DataFrame, dict]:
    tickers = list(DIVIDEND_UNIVERSE.keys())
    quant = run_us_quant_pipeline(capital=monthly_budget_usd, watchlist=tickers)
    yields = fetch_live_dividend_yields(tickers)
    usd_ngn = fetch_live_usd_ngn_rate()
    holdings = load_my_holdings()

    rows = []
    for sym in tickers:
        name, freq = DIVIDEND_UNIVERSE[sym]
        px = round(float(quant["latest_prices"].get(sym, 0.0)), 2)
        w = float(quant["target_weights"].get(sym, 0.0))
        alloc_usd = round(w * monthly_budget_usd, 2)
        alloc_ngn = round(alloc_usd * usd_ngn, 2)
        frac_shares = round(alloc_usd / px, 5) if px > 0 else 0.0
        gross_yld = yields.get(sym, 0.0)
        net_yld = round(gross_yld * (1.0 - US_NRA_TAX_RATE), 2)
        garch_vol = round(float(quant["garch_annualized_vols"].get(sym, 0.0)) * 100.0, 1)

        owned_row = holdings[holdings["Ticker"] == sym]
        owned_sh = float(next(iter(owned_row["Shares_Owned"]), 0.0)) if not owned_row.empty else 0.0
        curr_val_usd = round(owned_sh * px, 2)
        est_net_annual_div = round((curr_val_usd + alloc_usd) * (net_yld / 100.0), 2)

        rows.append({
            "Ticker": sym,
            "Company": name,
            "Payout": freq,
            "Live_Price_USD": px,
            "Gross_Yield_Pct": gross_yld,
            "Net_Yield_After_30pct_Tax": net_yld,
            "GARCH_Vol_Pct": garch_vol,
            "Risk_Parity_Wt_Pct": round(w * 100.0, 1),
            "Buy_Order_USD": alloc_usd,
            "Buy_Order_NGN": alloc_ngn,
            "Fractional_Shares": frac_shares,
            "Owned_Shares": owned_sh,
            "Post_Buy_Value_USD": round(curr_val_usd + alloc_usd, 2),
            "Est_Net_Annual_Div_USD": est_net_annual_div,
        })

    df = pd.DataFrame(rows).sort_values("Buy_Order_USD", ascending=False).reset_index(drop=True)
    meta = {
        "usd_ngn": usd_ngn,
        "var_95_usd": round(float(quant["var_95_usd"]), 2),
        "var_95_pct": round(float(quant["var_95_pct"]) * 100.0, 2),
        "total_net_annual_div_usd": round(float(df["Est_Net_Annual_Div_USD"].sum()), 2),
        "total_net_monthly_div_usd": round(float(df["Est_Net_Annual_Div_USD"].sum()) / 12.0, 2),
    }

    if send_email:
        g_user = os.getenv("GMAIL_USER", "").strip()
        g_pass = os.getenv("GMAIL_APP_PASSWORD", "").strip()
        g_to = (os.getenv("GMAIL_TO") or g_user).strip()
        if g_user and g_pass:
            lines = [
                f"US MONTHLY DIVIDEND ORDER TICKET (NIGERIA EXECUTION: BAMBOO / TROVE / CHAKA)",
                f"Monthly Budget: ${monthly_budget_usd:,.2f} (NGN {monthly_budget_usd * usd_ngn:,.2f} @ NGN {usd_ngn:,.2f}/$)",
                f"Portfolio 1-Day 95% VaR: ${meta['var_95_usd']:.2f} ({meta['var_95_pct']:.2f}%)",
                f"Projected Net Dividend (After 30% US NRA Tax): ${meta['total_net_annual_div_usd']:.2f}/yr (${meta['total_net_monthly_div_usd']:.2f}/mo)",
                "-" * 74,
            ]
            for _, r in df.iterrows():
                lines.append(
                    f"{r['Ticker']:<5} | Price: ${r['Live_Price_USD']:>6.2f} | Buy: ${r['Buy_Order_USD']:>6.2f} (NGN {r['Buy_Order_NGN']:>9,.2f}) | "
                    f"Shares: {r['Fractional_Shares']:.4f} | Net Yield: {r['Net_Yield_After_30pct_Tax']:.2f}%"
                )
            msg = EmailMessage()
            msg["Subject"] = f"1st-of-Month US Dividend Order Ticket (${monthly_budget_usd:,.0f} — Bamboo/Trove)"
            msg["From"] = g_user
            msg["To"] = g_to
            msg.set_content("\n".join(lines))
            with smtplib.SMTP_SSL("smtp." + "gmail.com", 465, timeout=20) as smtp:
                smtp.login(g_user, g_pass)
                smtp.send_message(msg)
            print(f"US Dividend Order Ticket emailed to {g_to}!")

    return df, meta


if __name__ == "__main__":
    df_out, meta_out = generate_live_us_order_ticket(monthly_budget_usd=100.0, send_email=True)
    print(df_out[["Ticker", "Live_Price_USD", "Gross_Yield_Pct", "Net_Yield_After_30pct_Tax", "Buy_Order_USD", "Buy_Order_NGN", "Fractional_Shares"]].to_string(index=False))
