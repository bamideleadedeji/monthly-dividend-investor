import streamlit as st
import pandas as pd
import plotly.express as px
from rebalance_engine import generate_live_us_order_ticket, load_my_holdings, save_real_purchase, DIVIDEND_UNIVERSE

st.set_page_config(page_title="US Monthly Dividend Engine — Nigeria Edition", layout="wide")

st.sidebar.title("US Monthly Dividend Engine")
st.sidebar.caption("100% Live US Market Data | Built for Nigerian Investors (Bamboo / Trove / Chaka)")

budget_usd = st.sidebar.number_input("Monthly Deployment Budget ($ USD)", min_value=10.0, max_value=50000.0, value=100.0, step=10.0)
broker_app = st.sidebar.selectbox("Nigerian US-Stock Broker App", ["Bamboo", "Trove", "Chaka"])


@st.cache_data(ttl=900)
def load_live_ticket(b_usd: float):
    return generate_live_us_order_ticket(monthly_budget_usd=b_usd, send_email=False)


df, meta = load_live_ticket(float(budget_usd))
usd_ngn = meta["usd_ngn"]

st.title("US Monthly Dividend Quantitative Engine (Live GARCH Risk-Parity — Zero Simulations)")
st.caption(f"Live FX: ₦{usd_ngn:,.2f} / $1.00 | Includes 30% US Non-Resident Alien (NRA) Dividend Withholding Tax Adjustment")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Monthly Order Budget", f"${budget_usd:,.2f}", f"₦{budget_usd * usd_ngn:,.2f} NGN")
k2.metric("1-Day 95% VaR", f"${meta['var_95_usd']:,.2f}", f"{meta['var_95_pct']:.2f}% Max Daily Risk")
k3.metric("Est. Net Annual Dividend", f"${meta['total_net_annual_div_usd']:,.2f}/yr", "After 30% US Tax")
k4.metric("Est. Net Monthly Income", f"${meta['total_net_monthly_div_usd']:,.2f}/mo", f"₦{meta['total_net_monthly_div_usd'] * usd_ngn:,.2f}/mo")

tab1, tab2, tab3 = st.tabs(["1. Live Order Ticket (Bamboo / Trove)", "2. Log Executed Purchase", "3. My Real US Holdings"])

with tab1:
    st.subheader(f"Convex Risk-Parity Fractional Order Ticket for {broker_app}")
    fig = px.bar(df, x="Ticker", y="Buy_Order_USD", color="Payout", text="Fractional_Shares", title="Optimal Monthly Allocation ($ USD) by GARCH(1,1) Risk-Parity")
    st.plotly_chart(fig, width="stretch")
    show_cols = ["Ticker", "Company", "Payout", "Live_Price_USD", "Gross_Yield_Pct", "Net_Yield_After_30pct_Tax", "GARCH_Vol_Pct", "Risk_Parity_Wt_Pct", "Buy_Order_USD", "Buy_Order_NGN", "Fractional_Shares"]
    st.dataframe(df[show_cols], width="stretch")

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
