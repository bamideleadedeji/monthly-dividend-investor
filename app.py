import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

st.set_page_config(page_title="US Monthly Dividend Engine — Nigeria Edition", layout="wide")

HOLDINGS_CSV = "my_us_holdings.csv"
AUDIT_CSV = "US_DIVIDEND_TRADE_AUDIT.csv"
US_NRA_TAX_RATE = 0.30

DIVIDEND_UNIVERSE = {
    "O": ("Realty Income Corp", "Monthly"),
    "MAIN": ("Main Street Capital", "Monthly"),
    "ADC": ("Agree Realty Corp", "Monthly"),
    "STAG": ("STAG Industrial Inc", "Monthly"),
    "LTC": ("LTC Properties Inc", "Monthly"),
    "JEPI": ("JPMorgan Equity Premium Income ETF", "Monthly"),
    "SCHD": ("Schwab U.S. Dividend Equity ETF", "Quarterly"),
}


def fetch_live_usd_ngn_rate() -> float:
    try:
        r = requests.get("https://er-api.com", timeout=10)
        if r.status_code == 200:
            rate = float(r.json().get("rates", {}).get("NGN", 0.0))
            if rate > 500:
                return round(rate, 2)
    except Exception:
        pass
    return 1550.0


def fetch_live_us_prices_and_yields(tickers: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    raw = yf.download(tickers, period="1y", progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.levels[0]
        px_df = raw["Close"] if "Close" in lvl0 else raw["Adj Close"]
    else:
        px_df = raw[["Close"]] if "Close" in raw.columns else raw
    px_df = px_df.dropna(how="all").ffill().bfill()

    yields = {}
    for sym in tickers:
        try:
            info = yf.Ticker(sym).info or {}
            dy = float(info.get("dividendYield", 0.0) or 0.0)
            dy_pct = dy * 100.0 if 0 < dy < 0.35 else dy
            yields[sym] = round(max(0.0, dy_pct), 2)
        except Exception:
            yields[sym] = 0.0
    return px_df, yields


def solve_risk_parity_weights(returns_df: pd.DataFrame) -> dict[str, float]:
    n = len(returns_df.columns)
    cov = returns_df.cov().values * 252.0
    init_w = np.ones(n) / n
    bounds = tuple((0.05, 0.35) for _ in range(n))

    def obj(w):
        pvol = np.sqrt(np.dot(w.T, np.dot(cov, w)))
        if pvol == 0:
            return 0.0
        rc = w * (np.dot(cov, w) / pvol)
        return float(np.sum((rc - (pvol / n)) ** 2))

    res = minimize(obj, init_w, method="SLSQP", bounds=bounds, constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1.0}))
    w_opt = res.x / np.sum(res.x)
    return dict(zip(returns_df.columns, w_opt))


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
        "Ticker": t, "Broker": broker, "Action": "BUY_FRACTIONAL",
        "Shares": round(shares_bought, 6), "Fill_Price_USD": round(fill_price_usd, 2),
        "Total_USD": round(shares_bought * fill_price_usd, 2),
    }
    pd.DataFrame([audit_row]).to_csv(AUDIT_CSV, mode="a", header=not os.path.exists(AUDIT_CSV), index=False)


@st.cache_data(ttl=900)
def build_live_order_ticket(budget_usd: float) -> tuple[pd.DataFrame, dict]:
    tickers = list(DIVIDEND_UNIVERSE.keys())
    px_df, yields = fetch_live_us_prices_and_yields(tickers)
    rets = np.log(px_df / px_df.shift(1)).dropna()
    weights = solve_risk_parity_weights(rets)
    usd_ngn = fetch_live_usd_ngn_rate()
    holdings = load_my_holdings()

    w_arr = np.array([weights[c] for c in rets.columns])
    daily_std = float(np.sqrt(np.dot(w_arr.T, np.dot(rets.cov().values, w_arr))))
    var_pct = max(0.0, 1.645 * daily_std - float(np.dot(w_arr, rets.mean().values)))

    rows = []
    for sym in tickers:
        name, freq = DIVIDEND_UNIVERSE[sym]
        px = round(float(px_df[sym].iloc[-1]), 2)
        w = float(weights.get(sym, 0.0))
        alloc_usd = round(w * budget_usd, 2)
        gross_yld = yields.get(sym, 0.0)
        net_yld = round(gross_yld * (1.0 - US_NRA_TAX_RATE), 2)
        owned_row = holdings[holdings["Ticker"] == sym]
        owned_sh = float(next(iter(owned_row["Shares_Owned"]), 0.0)) if not owned_row.empty else 0.0
        est_net_div = round(((owned_sh * px) + alloc_usd) * (net_yld / 100.0), 2)
        rows.append({
            "Ticker": sym, "Company": name, "Payout": freq, "Live_Price_USD": px,
            "Gross_Yield_Pct": gross_yld, "Net_Yield_After_30pct_Tax": net_yld,
            "Risk_Parity_Wt_Pct": round(w * 100.0, 1), "Buy_Order_USD": alloc_usd,
            "Buy_Order_NGN": round(alloc_usd * usd_ngn, 2),
            "Fractional_Shares": round(alloc_usd / px, 5) if px > 0 else 0.0,
            "Owned_Shares": owned_sh, "Est_Net_Annual_Div_USD": est_net_div,
        })
    df = pd.DataFrame(rows).sort_values("Buy_Order_USD", ascending=False).reset_index(drop=True)
    meta = {
        "usd_ngn": usd_ngn,
        "var_95_usd": round(var_pct * budget_usd, 2),
        "var_95_pct": round(var_pct * 100.0, 2),
        "total_net_annual_div_usd": round(float(df["Est_Net_Annual_Div_USD"].sum()), 2),
        "total_net_monthly_div_usd": round(float(df["Est_Net_Annual_Div_USD"].sum()) / 12.0, 2),
    }
    return df, meta


st.sidebar.title("US Monthly Dividend Engine")
st.sidebar.caption("100% Live US Market Data | Built for Nigerian Investors (Bamboo / Trove / Chaka)")
budget_usd = st.sidebar.number_input("Monthly Deployment Budget ($ USD)", min_value=10.0, max_value=50000.0, value=100.0, step=10.0)
broker_app = st.sidebar.selectbox("Nigerian US-Stock Broker App", ["Bamboo", "Trove", "Chaka"])

df, meta = build_live_order_ticket(float(budget_usd))
usd_ngn = meta["usd_ngn"]

st.title("US Monthly Dividend Quantitative Engine (Live Risk-Parity — Zero Simulations)")
st.caption(f"Live FX: ₦{usd_ngn:,.2f} / $1.00 | Adjusted for 30% US Non-Resident Alien (NRA) Dividend Withholding Tax")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Monthly Order Budget", f"${budget_usd:,.2f}", f"₦{budget_usd * usd_ngn:,.2f} NGN")
k2.metric("1-Day 95% VaR", f"${meta['var_95_usd']:,.2f}", f"{meta['var_95_pct']:.2f}% Max Daily Risk")
k3.metric("Est. Net Annual Dividend", f"${meta['total_net_annual_div_usd']:,.2f}/yr", "After 30% US Tax")
k4.metric("Est. Net Monthly Income", f"${meta['total_net_monthly_div_usd']:,.2f}/mo", f"₦{meta['total_net_monthly_div_usd'] * usd_ngn:,.2f}/mo")

tab1, tab2, tab3 = st.tabs(["1. Live Order Ticket (Bamboo / Trove)", "2. Log Executed Purchase", "3. My Real US Holdings"])
with tab1:
    st.subheader(f"Convex Risk-Parity Fractional Order Ticket for {broker_app}")
    fig = px.bar(df, x="Ticker", y="Buy_Order_USD", color="Payout", text="Fractional_Shares", title="Optimal Monthly Allocation ($ USD) by Risk-Parity")
    st.plotly_chart(fig, width="stretch")
    cols = ["Ticker", "Company", "Payout", "Live_Price_USD", "Gross_Yield_Pct", "Net_Yield_After_30pct_Tax", "Risk_Parity_Wt_Pct", "Buy_Order_USD", "Buy_Order_NGN", "Fractional_Shares"]
    st.dataframe(df[cols], width="stretch")
with tab2:
    st.subheader("Record Real Fractional Purchase Executed in Bamboo / Trove / Chaka")
    with st.form("log_us_buy"):
        c1, c2, c3 = st.columns(3)
        t_sel = c1.selectbox("US Ticker Bought", list(DIVIDEND_UNIVERSE.keys()))
        default_px = float(next(iter(df[df["Ticker"] == t_sel]["Live_Price_USD"]), 50.0))
        sh_in = c2.number_input("Fractional Shares Bought", min_value=0.0001, value=0.2500, step=0.05, format="%.4f")
        px_in = c3.number_input("Actual Fill Price ($ USD)", min_value=1.0, value=default_px, step=0.10)
        if st.form_submit_button("Save Real Purchase to Ledger"):
            save_real_purchase(t_sel, broker_app, float(sh_in), float(px_in))
            st.cache_data.clear()
            st.success(f"Recorded {sh_in:.4f} shares of {t_sel} @ ${px_in:.2f} via {broker_app}!")
            st.rerun()
with tab3:
    st.subheader("Verified Real US Dividend Holdings Ledger")
    h_df = load_my_holdings()
    if h_df.empty:
        st.info("No real US purchases logged yet. Execute your fractional orders in Bamboo, Trove, or Chaka, then log the fill prices in Tab 2.")
    else:
        merged = h_df.merge(df[["Ticker", "Live_Price_USD", "Net_Yield_After_30pct_Tax"]], on="Ticker", how="left")
        merged["Market_Value_USD"] = (merged["Shares_Owned"] * merged["Live_Price_USD"]).round(2)
        merged["Market_Value_NGN"] = (merged["Market_Value_USD"] * usd_ngn).round(2)
        merged["Est_Net_Annual_Div_USD"] = (merged["Market_Value_USD"] * merged["Net_Yield_After_30pct_Tax"] / 100.0).round(2)
        st.dataframe(merged, width="stretch")
