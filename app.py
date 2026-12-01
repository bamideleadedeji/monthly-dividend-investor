import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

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
    "JEPQ": ("JPMorgan Nasdaq Equity Premium ETF", "Monthly"),
    "SCHD": ("Schwab U.S. Dividend Equity ETF", "Quarterly"),
}


def fetch_live_usd_ngn_rate() -> float:
    try:
        fx = yf.download("NGN=X", period="5d", progress=False, auto_adjust=True)
        close_s = fx["Close"] if "Close" in fx.columns else fx.iloc[:, 0]
        if isinstance(close_s, pd.DataFrame):
            close_s = close_s.iloc[:, 0]
        val = float(close_s.dropna().iloc[-1])
        if val > 500:
            return round(val, 2)
    except Exception:
        pass
    return 1550.0


def fetch_live_us_metrics(tickers: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    raw = yf.download(tickers, period="6mo", progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        px_df = raw.xs("Close", axis=1, level=0) if "Close" in raw.columns.get_level_values(0) else raw.xs("Adj Close", axis=1, level=0)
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
    audit_row = {"Timestamp_WAT": (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S WAT"), "Ticker": t, "Broker": broker, "Action": "BUY_FRACTIONAL", "Shares": round(shares_bought, 6), "Fill_Price_USD": round(fill_price_usd, 2), "Total_USD": round(shares_bought * fill_price_usd, 2)}
    pd.DataFrame([audit_row]).to_csv(AUDIT_CSV, mode="a", header=not os.path.exists(AUDIT_CSV), index=False)


@st.cache_data(ttl=900)
def build_live_dip_buy_ticket(budget_usd: float) -> tuple[pd.DataFrame, dict]:
    tickers = list(DIVIDEND_UNIVERSE.keys())
    px_df, yields = fetch_live_us_metrics(tickers)
    usd_ngn = fetch_live_usd_ngn_rate()
    holdings = load_my_holdings()

    raw_scores = {}
    metrics_cache = {}
    for sym in tickers:
        s = px_df[sym].dropna()
        px = round(float(s.iloc[-1]), 2)
        ema50 = float(s.ewm(span=50, adjust=False).mean().iloc[-1])
        delta = s.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = round(float((100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))).iloc[-1]), 1)
        gross_yld = yields.get(sym, 0.0)
        net_yld = round(gross_yld * (1.0 - US_NRA_TAX_RATE), 2)
        discount_pct = round(((ema50 - px) / max(ema50, 1e-6)) * 100.0, 2)
        # Dynamic Dip-Buy Score: rewards high net yield + oversold RSI (<50) + price below EMA50
        dip_bonus = max(0.0, (55.0 - rsi) * 0.12) + max(0.0, discount_pct * 0.45)
        score = round(max(0.5, net_yld + dip_bonus), 2)
        raw_scores[sym] = score
        metrics_cache[sym] = (px, round(ema50, 2), rsi, gross_yld, net_yld, discount_pct, score)

    tot_score = sum(raw_scores.values()) or 1.0
    rows = []
    for sym in tickers:
        name, freq = DIVIDEND_UNIVERSE[sym]
        px, ema50, rsi, gross_yld, net_yld, disc_pct, score = metrics_cache[sym]
        wt = raw_scores[sym] / tot_score
        alloc_usd = round(wt * budget_usd, 2)
        owned_row = holdings[holdings["Ticker"] == sym]
        owned_sh = float(next(iter(owned_row["Shares_Owned"]), 0.0)) if not owned_row.empty else 0.0
        est_net_div = round(((owned_sh * px) + alloc_usd) * (net_yld / 100.0), 2)
        timing_tag = "BUY THE DIP (Below EMA50)" if px < ema50 and rsi < 50 else ("ACCUMULATE (Neutral RSI)" if rsi <= 65 else "WAIT / OVERBOUGHT (RSI > 65)")
        rows.append({
            "Ticker": sym, "Company": name, "Payout": freq, "Live_Price_USD": px, "EMA50_USD": ema50,
            "RSI_14": rsi, "Net_Yield_After_30pct_Tax": net_yld, "Dip_Buy_Score": score,
            "Timing_Signal": timing_tag, "Target_Wt_Pct": round(wt * 100.0, 1),
            "Buy_Order_USD": alloc_usd, "Buy_Order_NGN": round(alloc_usd * usd_ngn, 2),
            "Fractional_Shares": round(alloc_usd / px, 5) if px > 0 else 0.0,
            "Owned_Shares": owned_sh, "Est_Net_Annual_Div_USD": est_net_div,
        })
    df = pd.DataFrame(rows).sort_values("Dip_Buy_Score", ascending=False).reset_index(drop=True)
    meta = {
        "usd_ngn": usd_ngn,
        "total_net_annual_div_usd": round(float(df["Est_Net_Annual_Div_USD"].sum()), 2),
        "total_net_monthly_div_usd": round(float(df["Est_Net_Annual_Div_USD"].sum()) / 12.0, 2),
    }
    return df, meta


st.sidebar.title("US Monthly Dividend Engine")
st.sidebar.caption("Live US Prices + Live NGN=X FX + Dynamic Dip-Buy Ranking (Bamboo / Trove / Chaka)")
budget_usd = st.sidebar.number_input("Deployment Budget ($ USD)", min_value=5.0, max_value=50000.0, value=50.0, step=5.0)
broker_app = st.sidebar.selectbox("Nigerian US-Stock Broker App", ["Bamboo", "Trove", "Chaka"])

df, meta = build_live_dip_buy_ticket(float(budget_usd))
usd_ngn = meta["usd_ngn"]

st.title("US Monthly Dividend Engine — Live Dip-Buy & Yield Ranker (Zero Simulations)")
st.caption(f"Live Yahoo FX: ₦{usd_ngn:,.2f} / $1.00 | Ranked by Net After-Tax Yield (30% US NRA Tax) + Live RSI(14) & EMA50 Pullback Discount")

k1, k2, k3 = st.columns(3)
k1.metric("Target Deployment Budget", f"${budget_usd:,.2f}", f"₦{budget_usd * usd_ngn:,.2f} NGN")
k2.metric("Est. Net Annual Dividend", f"${meta['total_net_annual_div_usd']:,.2f}/yr", "After 30% US Tax")
k3.metric("Est. Net Monthly Income", f"${meta['total_net_monthly_div_usd']:,.2f}/mo", f"₦{meta['total_net_monthly_div_usd'] * usd_ngn:,.2f}/mo")

tab1, tab2, tab3 = st.tabs(["1. Live Dip-Buy Ranking (Bamboo)", "2. Log Executed Purchase", "3. My Real US Holdings"])
with tab1:
    fig = px.bar(df, x="Ticker", y="Dip_Buy_Score", color="Timing_Signal", text="Buy_Order_USD", title="Live Dip-Buy Score (Higher = Better Yield + Pullback Discount Today)")
    st.plotly_chart(fig, width="stretch")
    cols = ["Ticker", "Company", "Payout", "Live_Price_USD", "EMA50_USD", "RSI_14", "Net_Yield_After_30pct_Tax", "Timing_Signal", "Buy_Order_USD", "Buy_Order_NGN", "Fractional_Shares"]
    st.dataframe(df[cols], width="stretch")
with tab2:
    with st.form("log_us_buy"):
        c1, c2, c3 = st.columns(3)
        t_sel = c1.selectbox("US Ticker Bought", list(DIVIDEND_UNIVERSE.keys()))
        default_px = float(next(iter(df[df["Ticker"] == t_sel]["Live_Price_USD"]), 50.0))
        sh_in = c2.number_input("Fractional Shares Bought", min_value=0.0001, value=0.1000, step=0.05, format="%.4f")
        px_in = c3.number_input("Actual Fill Price ($ USD)", min_value=1.0, value=default_px, step=0.10)
        if st.form_submit_button("Save Real Purchase to Ledger"):
            save_real_purchase(t_sel, broker_app, float(sh_in), float(px_in))
            st.cache_data.clear()
            st.success(f"Recorded {sh_in:.4f} shares of {t_sel} @ ${px_in:.2f} via {broker_app}!")
            st.rerun()
with tab3:
    h_df = load_my_holdings()
    if h_df.empty:
        st.info("No real US purchases logged yet. Buy in bits on Bamboo at your convenience, then log each fill in Tab 2.")
    else:
        merged = h_df.merge(df[["Ticker", "Live_Price_USD", "Net_Yield_After_30pct_Tax"]], on="Ticker", how="left")
        merged["Market_Value_USD"] = (merged["Shares_Owned"] * merged["Live_Price_USD"]).round(2)
        merged["Market_Value_NGN"] = (merged["Market_Value_USD"] * usd_ngn).round(2)
        merged["Est_Net_Annual_Div_USD"] = (merged["Market_Value_USD"] * merged["Net_Yield_After_30pct_Tax"] / 100.0).round(2)
        st.dataframe(merged, width="stretch")

