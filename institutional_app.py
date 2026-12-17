"""Institutional Dividend Income Research Platform ? Reusable Multi-User Desk."""
from pathlib import Path
import pandas as pd
import streamlit as st
from src.live_audit import (
    WALLET_PAYOUT_LOG_CSV,
    fetch_verified_ticker_audit,
    record_wallet_payout_reconciliation,
    settle_broker_dividend_usd,
)
from src.institutional_income_platform import (
    MacroSnapshot,
    build_optimal_income_portfolio,
    fetch_live_macro_snapshot,
    generate_investment_committee_brief,
    reconcile_holdings_vs_optimal,
    refresh_universe_with_yfinance,
)


def render_institutional_desk(show_personal_ledger: bool = False, configure_page: bool = False) -> None:
    if configure_page:
        st.set_page_config(page_title="Institutional Dividend Income Research Platform", layout="wide")

    st.title("Institutional Dividend Income Research Platform")
    st.caption(
        "25-Ticker US Monthly + Quarterly Dividend Universe | Safety >= 65 Gate | "
        "30% US W-8BEN Withholding Modeling"
    )

    st.sidebar.header("Client Portfolio & Macro Inputs")
    use_live = st.sidebar.toggle("Use Live yfinance (^TNX, ^IRX, ^VIX + 25 Tickers)", value=True)
    cash_usd = st.sidebar.number_input("Investment Budget ($)", min_value=20.0, max_value=1000000.0, value=1000.0, step=50.0)
    reserve_pct = st.sidebar.slider("Cash Reserve Buffer (%)", min_value=0, max_value=50, value=10, step=5) / 100.0
    max_pos = st.sidebar.slider("Max Portfolio Positions", min_value=2, max_value=12, value=6, step=1)
    t10 = st.sidebar.number_input("US 10Y Yield (%)", min_value=0.5, max_value=12.0, value=4.25, step=0.05)
    t2 = st.sidebar.number_input("US 2Y / Short Yield (%)", min_value=0.5, max_value=12.0, value=4.05, step=0.05)
    vix = st.sidebar.number_input("VIX", min_value=8.0, max_value=80.0, value=15.8, step=0.5)
    cpi = st.sidebar.number_input("US CPI YoY (%)", min_value=0.0, max_value=15.0, value=2.70, step=0.1)

    fallback_macro = MacroSnapshot(treasury_10y_pct=t10, treasury_2y_pct=t2, vix=vix, cpi_yoy_pct=cpi)
    if use_live:
        macro, feed_note = fetch_live_macro_snapshot(fallback_macro)
    else:
        macro, feed_note = fallback_macro, "MANUAL sidebar macro inputs"
    st.sidebar.caption(feed_note)

    res = build_optimal_income_portfolio(cash_usd, reserve_pct, max_pos, macro)
    if use_live:
        res["universe"], hits = refresh_universe_with_yfinance(res["universe"])
        st.sidebar.caption(f"Live prices refreshed: {hits}/25 tickers")
    gov = res["governance"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Macro Regime", gov["regime"], f"Curve: {macro.treasury_10y_pct - macro.treasury_2y_pct:+.2f}%")
    c2.metric("Research Winner", gov["research_winner"], "Heuristic ranking (no backtest)")
    c3.metric("Production Winner", gov["production_winner"], f"Gate: {gov['approval']}")
    c4.metric(
        "After-Tax Annual Income",
        f"${res['expected_annual_after_tax_usd']:.2f}",
        f"${res['expected_monthly_avg_usd']:.2f}/mo avg",
    )
    c5.metric("Income-at-Risk / Div", res["income_at_risk"], f"Score: {res['diversification_score']}/100")

    tab_names = [
        "Optimal Allocation & 12M Calendar",
        "10-Strategy Research Competition",
        "25-Ticker Monthly & Quarterly Universe",
        "Investment Committee Brief",
        "Live Verified Audit (No Fallbacks)",
    ]
    if show_personal_ledger:
        tab_names.insert(1, "Personal Holdings Reconciliation")

    tabs = st.tabs(tab_names)
    t_idx = 0
    with tabs[t_idx]:
        alloc_cols = [
            "Ticker", "Name", "Frequency", "Cycle", "Weight_Pct", "Deploy_USD",
            "Est_Shares", "Gross_Yield_Pct", "After_Tax_Yield_Pct", "Safety_Score",
            "Income_Quality_Score", "Explainable_Reason",
        ]
        st.dataframe(res["allocation"][alloc_cols], use_container_width=True)
        st.subheader("Projected 12-Month After-Tax Cash-Flow Calendar (USD)")
        st.bar_chart(res["monthly_cashflow_usd"])
    t_idx += 1

    if show_personal_ledger:
        with tabs[t_idx]:
            st.caption("Private owner view: reconciles Bamboo/Raenest positions in my_us_holdings.csv against target weights.")
            rec_df = reconcile_holdings_vs_optimal(res, "my_us_holdings.csv", drift_band_pct=1.5)
            st.dataframe(rec_df, use_container_width=True)
        t_idx += 1

    with tabs[t_idx]:
        st.dataframe(res["leaderboard"], use_container_width=True)
    t_idx += 1

    with tabs[t_idx]:
        freq_filter = st.multiselect("Payout Frequency", ["Monthly", "Quarterly"], default=["Monthly", "Quarterly"])
        u_df = res["universe"]
        st.dataframe(u_df[u_df["Frequency"].isin(freq_filter)], use_container_width=True)
    t_idx += 1

    with tabs[t_idx]:
        brief = generate_investment_committee_brief(res)
        st.download_button("Download Investment Committee Brief (.txt)", brief, file_name="investment_committee_brief.txt")
        st.code(brief, language="text")
    t_idx += 1

    with tabs[t_idx]:
        st.caption("Live exchange prices, 365-day cash distributions, realized 1Y volatility, and beta vs. SPY. Unavailable fields stay NaN.")
        raw_tkrs = st.text_input("Tickers to Audit", value="JEPQ, MAIN, LTC, VOO, XOM")
        audit_list = [x.strip().upper() for x in raw_tkrs.split(",") if x.strip()]
        if audit_list:
            st.dataframe(fetch_verified_ticker_audit(audit_list), use_container_width=True)
        gross_test = st.number_input("Test Broker Gross Dividend Credit ($)", min_value=0.01, max_value=1000.0, value=0.02, step=0.01)
        st.json(settle_broker_dividend_usd(gross_test))
        st.subheader("Wallet Payout Reconciliation Log (Bamboo & Raenest)")
        with st.form("wallet_payout_form"):
            p_date = st.text_input("Payment Date (YYYY-MM-DD)", value="2026-12-15")
            p_broker = st.selectbox("Broker", ["Bamboo", "Raenest"])
            p_ticker = st.text_input("Ticker", value="MAIN")
            p_gross = st.number_input("Gross Dividend ($)", min_value=0.01, max_value=10000.0, value=0.02, step=0.01)
            p_actual = st.number_input("Actual Wallet Credit ($)", min_value=0.00, max_value=10000.0, value=0.01, step=0.01)
            if st.form_submit_button("Log & Reconcile Payout"):
                record_wallet_payout_reconciliation(p_date, p_broker, p_ticker, p_gross, p_actual)
        if Path(WALLET_PAYOUT_LOG_CSV).exists():
            st.dataframe(pd.read_csv(WALLET_PAYOUT_LOG_CSV), use_container_width=True)


if __name__ == "__main__":
    render_institutional_desk(show_personal_ledger=False, configure_page=True)
