import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="US Monthly & Quarterly Dividend Engine - Institutional Nigeria Edition", layout="wide")

HOLDINGS_CSV = "my_us_holdings.csv"
AUDIT_CSV = "US_DIVIDEND_TRADE_AUDIT.csv"
US_NRA_TAX_RATE = 0.30

# 14-Ticker Institutional Ranked Universe (8 Monthly Payers + 6 Quarterly Compounders)
DIVIDEND_UNIVERSE = {
    # Phase 1: Monthly Dividend Payers (Ranked #1 - #8)
    "JEPQ": ("JPMorgan Nasdaq Equity Premium ETF", "Monthly", "Covered-Call ETF", 12.0, 1),
    "JEPI": ("JPMorgan Equity Premium Income ETF", "Monthly", "Covered-Call ETF", 10.0, 2),
    "O":    ("Realty Income Corp", "Monthly", "Retail Net-Lease REIT", 8.0, 3),
    "MAIN": ("Main Street Capital", "Monthly", "Private Credit BDC", 8.0, 4),
    "DIVO": ("Amplify CWP Enhanced Dividend ETF", "Monthly", "Tactical Covered-Call ETF", 7.0, 5),
    "ADC":  ("Agree Realty Corp", "Monthly", "Retail Net-Lease REIT", 5.0, 6),
    "STAG": ("STAG Industrial Inc", "Quarterly", "Industrial Logistics REIT", 5.0, 7),
    "LTC":  ("LTC Properties Inc", "Monthly", "Healthcare Senior REIT", 5.0, 8),
    # Phase 2: Quarterly Dividend Compounders (Ranked #1 - #6)
    "VOO":  ("Vanguard S&P 500 ETF", "Quarterly", "Core S&P 500 ETF", 10.0, 1),
    "SCHD": ("Schwab U.S. Dividend Equity ETF", "Quarterly", "Dividend Growth ETF", 8.0, 2),
    "JPM":  ("JPMorgan Chase & Co.", "Quarterly", "Money-Center Bank", 6.0, 3),
    "XOM":  ("Exxon Mobil Corp", "Quarterly", "Energy Dividend Major", 6.0, 4),
    "JNJ":  ("Johnson & Johnson", "Quarterly", "Healthcare Dividend King", 5.0, 5),
    "PG":   ("Procter & Gamble Co.", "Quarterly", "Consumer Staples King", 5.0, 6),
}

def fetch_live_usd_ngn_rate() -> float:
    try:
        fx = yf.download("NGN=X", period="5d", progress=False, auto_adjust=True)
        col = fx.xs("Close", axis=1, level=0).iloc[:, 0] if isinstance(fx.columns, pd.MultiIndex) else fx["Close"]
        val = float(col.dropna().iloc[-1])
        if val > 500:
            return round(val, 2)
    except Exception:
        pass
    return 1550.0

def fetch_live_market_and_dividends(tickers: list[str]) -> tuple[pd.DataFrame, pd.Series, dict[str, float]]:
    all_syms = list(dict.fromkeys(tickers + ["SPY"]))
    raw = yf.download(all_syms, period="1y", progress=False, auto_adjust=False)
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        px_all = raw.xs("Close", axis=1, level=0) if "Close" in lvl0 else raw.xs("Adj Close", axis=1, level=0)
    else:
        px_all = raw[["Close"]] if "Close" in raw.columns else raw
    px_all = px_all.dropna(how="all").ffill().bfill()
    spy_s = px_all["SPY"] if "SPY" in px_all.columns else pd.Series(dtype=float)
    px_df = px_all[[t for t in tickers if t in px_all.columns]]

    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=366)
    yields = {}
    for sym in tickers:
        last_px = float(px_df[sym].iloc[-1]) if sym in px_df.columns else 0.0
        gross_pct = 0.0
        try:
            tk = yf.Ticker(sym)
            divs = tk.dividends
            if divs is not None and not divs.empty and last_px > 0:
                idx = divs.index.tz_localize("UTC") if divs.index.tz is None else divs.index.tz_convert("UTC")
                trailing_12m = float(divs[idx >= cutoff].sum())
                if trailing_12m > 0:
                    gross_pct = (trailing_12m / last_px) * 100.0
            if gross_pct <= 0:
                info = tk.info or {}
                dy = float(info.get("dividendYield", 0.0) or info.get("trailingAnnualDividendYield", 0.0) or 0.0)
                gross_pct = dy * 100.0 if 0 < dy < 0.35 else dy
        except Exception:
            gross_pct = 0.0
        yields[sym] = round(max(0.0, gross_pct), 2)
    return px_df, spy_s, yields

def load_my_holdings() -> pd.DataFrame:
    cols = ["Ticker", "Broker_App", "Shares_Owned", "Avg_Cost_USD"]
    if not os.path.exists(HOLDINGS_CSV):
        pd.DataFrame(columns=cols).to_csv(HOLDINGS_CSV, index=False)
    df = pd.read_csv(HOLDINGS_CSV)
    if not df.empty:
        df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
        df["Broker_App"] = df["Broker_App"].astype(str).str.strip()
    return df

def save_real_purchase(ticker: str, broker: str, shares_bought: float, fill_price_usd: float) -> None:
    df = load_my_holdings()
    t = ticker.strip().upper()
    b = broker.strip()
    mask = (df["Ticker"] == t) & (df["Broker_App"].str.lower() == b.lower()) if not df.empty else pd.Series(dtype=bool)
    existing = df[mask] if not df.empty else pd.DataFrame()
    if not existing.empty:
        old_sh = float(next(iter(existing["Shares_Owned"]), 0.0))
        old_cost = float(next(iter(existing["Avg_Cost_USD"]), fill_price_usd))
        new_sh = round(old_sh + shares_bought, 8)
        new_avg = round(((old_sh * old_cost) + (shares_bought * fill_price_usd)) / max(new_sh, 1e-9), 4)
        df = df[~mask]
        row = {"Ticker": t, "Broker_App": b, "Shares_Owned": new_sh, "Avg_Cost_USD": new_avg}
    else:
        row = {"Ticker": t, "Broker_App": b, "Shares_Owned": round(shares_bought, 8), "Avg_Cost_USD": round(fill_price_usd, 4)}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(HOLDINGS_CSV, index=False)
    audit_row = {"Timestamp_WAT": (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S WAT"), "Ticker": t, "Broker": b, "Action": "BUY_FRACTIONAL", "Shares": round(shares_bought, 8), "Fill_Price_USD": round(fill_price_usd, 2), "Total_USD": round(shares_bought * fill_price_usd, 2)}
    pd.DataFrame([audit_row]).to_csv(AUDIT_CSV, mode="a", header=not os.path.exists(AUDIT_CSV), index=False)

@st.cache_data(ttl=900)
def build_institutional_dividend_plan(
    available_cash_usd: float,
    cash_reserve_pct: float = 10.0,
    payout_filter: str = "Monthly Only (Priority)",
    max_picks: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    holdings = load_my_holdings()
    extra_syms = [s for s in holdings["Ticker"].unique().tolist() if s not in DIVIDEND_UNIVERSE] if not holdings.empty else []
    all_universe_tickers = list(DIVIDEND_UNIVERSE.keys())
    all_fetch_tickers = all_universe_tickers + extra_syms

    px_df, spy_s, yields = fetch_live_market_and_dividends(all_fetch_tickers)
    usd_ngn = fetch_live_usd_ngn_rate()
    spy_rets = np.log(spy_s / spy_s.shift(1)).dropna() if not spy_s.empty else pd.Series(dtype=float)

    deployable_usd = round(available_cash_usd * (1.0 - cash_reserve_pct / 100.0), 2)
    reserve_usd = round(available_cash_usd - deployable_usd, 2)

    existing_vals = {}
    for sym in all_universe_tickers:
        px_now = float(px_df[sym].iloc[-1]) if sym in px_df.columns else 0.0
        sh = float(holdings.loc[holdings["Ticker"] == sym, "Shares_Owned"].sum()) if not holdings.empty else 0.0
        existing_vals[sym] = round(sh * px_now, 2)

    holding_rows = []
    extra_existing_usd = 0.0
    extra_annual_div_usd = 0.0
    if not holdings.empty:
        for _, h in holdings.iterrows():
            sym = str(h["Ticker"]).strip().upper()
            brk = str(h["Broker_App"]).strip()
            sh = float(h["Shares_Owned"])
            avg_c = float(h["Avg_Cost_USD"])
            px_now = round(float(px_df[sym].iloc[-1]), 2) if sym in px_df.columns else avg_c
            mkt_val = round(sh * px_now, 2)
            cost_val = round(sh * avg_c, 2)
            pnl_usd = round(mkt_val - cost_val, 2)
            gross_y = yields.get(sym, 0.0)
            net_y = round(gross_y * (1.0 - US_NRA_TAX_RATE), 2)
            ann_div = round(mkt_val * (net_y / 100.0), 2)
            if sym in DIVIDEND_UNIVERSE:
                comp_name, freq, sector, _, _ = DIVIDEND_UNIVERSE[sym]
            else:
                comp_name, freq, sector = (sym, "Quarterly", "Core Satellite Equity")
                extra_existing_usd += mkt_val
                extra_annual_div_usd += ann_div
            holding_rows.append({
                "Ticker": sym, "Company": comp_name, "Broker_App": brk, "Payout": freq, "Sector": sector,
                "Shares_Owned": sh, "Avg_Cost_USD": avg_c, "Live_Price_USD": px_now,
                "Cost_Basis_USD": cost_val, "Market_Value_USD": mkt_val, "Unrealized_PnL_USD": pnl_usd,
                "Net_Yield_Pct": net_y, "Est_Net_Annual_Div_USD": ann_div, "Est_Net_Monthly_Div_USD": round(ann_div / 12.0, 2),
            })

    holdings_summary_df = pd.DataFrame(holding_rows)
    total_existing_usd = round(sum(existing_vals.values()) + extra_existing_usd, 2)
    post_total_equity = round(total_existing_usd + deployable_usd, 2)

    # Filter active buy candidates by Monthly vs. Quarterly sleeve
    if payout_filter.startswith("Monthly"):
        active_tickers = [s for s, v in DIVIDEND_UNIVERSE.items() if v[1] == "Monthly"]
    elif payout_filter.startswith("Quarterly"):
        active_tickers = [s for s, v in DIVIDEND_UNIVERSE.items() if v[1] == "Quarterly"]
    else:
        active_tickers = list(DIVIDEND_UNIVERSE.keys())

    active_target_sum = sum(DIVIDEND_UNIVERSE[s][3] for s in active_tickers) or 100.0

    raw_priority = {}
    cache = {}
    for sym in all_universe_tickers:
        name, freq, sector, raw_target_wt, tier_rank = DIVIDEND_UNIVERSE[sym]
        norm_target_wt = round((raw_target_wt / active_target_sum) * 100.0, 1) if sym in active_tickers else 0.0
        s = px_df[sym].dropna()
        px = round(float(s.iloc[-1]), 2)
        ema50 = round(float(s.ewm(span=50, adjust=False).mean().iloc[-1]), 2)
        delta = s.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = round(float((100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))).iloc[-1]), 1)

        rets = np.log(s / s.shift(1)).dropna()
        ann_vol = round(float(rets.std() * np.sqrt(252) * 100.0), 1)
        max_dd = round(float(((s / s.cummax()) - 1.0).min() * 100.0), 1)
        beta = 1.0
        if not spy_rets.empty:
            aligned = pd.concat([rets, spy_rets], axis=1).dropna()
            if len(aligned) > 30 and aligned.iloc[:, 1].var() > 0:
                beta = round(float(aligned.iloc[:, 0].cov(aligned.iloc[:, 1]) / aligned.iloc[:, 1].var()), 2)

        gross_yld = yields.get(sym, 0.0)
        net_yld = round(gross_yld * (1.0 - US_NRA_TAX_RATE), 2)
        curr_wt = round((existing_vals[sym] / max(post_total_equity, 1.0)) * 100.0, 1)
        underweight_gap = max(0.0, norm_target_wt - curr_wt)

        yld_pts = min(35.0, net_yld * 5.2)
        disc_pct = ((ema50 - px) / max(ema50, 1e-6)) * 100.0
        tech_pts = min(35.0, max(5.0, (65.0 - rsi) * 0.75 + max(0.0, disc_pct * 2.5)))
        risk_pts = min(30.0, max(5.0, 32.0 - ann_vol * 0.55))
        comp_score = round(yld_pts + tech_pts + risk_pts, 1)

        if sym in active_tickers and underweight_gap > 0.5:
            alloc_driver = (underweight_gap + 1.0) * (comp_score / 50.0)
        else:
            alloc_driver = 0.0
        raw_priority[sym] = alloc_driver
        cache[sym] = (px, ema50, rsi, gross_yld, net_yld, ann_vol, max_dd, beta, curr_wt, norm_target_wt, underweight_gap, comp_score, tier_rank)

    tot_driver = sum(raw_priority.values()) or 1.0
    rows = []
    for sym in all_universe_tickers:
        name, freq, sector, _, _ = DIVIDEND_UNIVERSE[sym]
        px, ema50, rsi, gross_yld, net_yld, ann_vol, max_dd, beta, curr_wt, norm_target_wt, uw_gap, comp_score, tier_rank = cache[sym]
        buy_usd = round((raw_priority[sym] / tot_driver) * deployable_usd, 2) if sym in active_tickers else 0.0
        post_val = round(existing_vals[sym] + buy_usd, 2)
        post_wt = round((post_val / max(post_total_equity, 1.0)) * 100.0, 1)
        est_net_div = round(post_val * (net_yld / 100.0), 2)
        if sym not in active_tickers:
            action = f"SLEEVE EXCLUDED ({freq})"
        elif uw_gap <= 0.5:
            action = "HOLD (Near Target)"
        else:
            action = "BUY THE DIP" if (px < ema50 and rsi < 50) else "ACCUMULATE"
        rows.append({
            "Sleeve_Rank": tier_rank, "Ticker": sym, "Company": name, "Payout": freq, "Sector": sector,
            "Live_Price_USD": px, "EMA50_USD": ema50, "RSI_14": rsi,
            "Gross_Yield_Pct": gross_yld, "Net_Yield_After_30pct_Tax": net_yld,
            "Ann_Vol_Pct": ann_vol, "Max_DD_Pct": max_dd, "Beta": beta,
            "Quality_Score": comp_score, "Current_Wt_Pct": curr_wt, "Target_Wt_Pct": norm_target_wt,
            "Post_Buy_Wt_Pct": post_wt, "Action": action,
            "Buy_Order_USD": buy_usd, "Buy_Order_NGN": round(buy_usd * usd_ngn, 2),
            "Fractional_Shares": round(buy_usd / px, 5) if px > 0 else 0.0,
            "Post_Buy_Value_USD": post_val, "Est_Net_Annual_Div_USD": est_net_div,
        })

    df = pd.DataFrame(rows).sort_values(["Quality_Score", "Sleeve_Rank"], ascending=[False, True]).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))

    # Concentrate deployable cash into Top 1, 2, or 3 picks to minimize broker commissions
    if max_picks > 0 and deployable_usd > 0:
        elig = df[df["Buy_Order_USD"] > 0].head(max_picks)
        if not elig.empty:
            top_syms = set(elig["Ticker"].tolist())
            sub_tot = float(elig["Buy_Order_USD"].sum()) or 1.0
            for idx, r in df.iterrows():
                sym = r["Ticker"]
                new_buy = round((float(r["Buy_Order_USD"]) / sub_tot) * deployable_usd, 2) if sym in top_syms else 0.0
                new_post = round(existing_vals[sym] + new_buy, 2)
                df.at[idx, "Buy_Order_USD"] = new_buy
                df.at[idx, "Buy_Order_NGN"] = round(new_buy * usd_ngn, 2)
                df.at[idx, "Fractional_Shares"] = round(new_buy / float(r["Live_Price_USD"]), 5) if float(r["Live_Price_USD"]) > 0 else 0.0
                df.at[idx, "Post_Buy_Value_USD"] = new_post
                df.at[idx, "Post_Buy_Wt_Pct"] = round((new_post / max(post_total_equity, 1.0)) * 100.0, 1)
                df.at[idx, "Est_Net_Annual_Div_USD"] = round(new_post * (float(r["Net_Yield_After_30pct_Tax"]) / 100.0), 2)
                if sym in active_tickers and sym not in top_syms and new_buy == 0.0 and "Near Target" not in str(r["Action"]):
                    df.at[idx, "Action"] = f"DEFERRED (Top-{max_picks} Focus)"

    total_ann_div = round(float(df["Est_Net_Annual_Div_USD"].sum()) + extra_annual_div_usd, 2)
    meta = {
        "usd_ngn": usd_ngn, "deployable_usd": deployable_usd, "reserve_usd": reserve_usd,
        "existing_portfolio_usd": total_existing_usd,
        "post_total_equity": post_total_equity,
        "total_net_annual_div_usd": total_ann_div,
        "total_net_monthly_div_usd": round(total_ann_div / 12.0, 2),
        "portfolio_beta": round(float((df["Beta"] * (df["Post_Buy_Wt_Pct"] / 100.0)).sum()), 2),
    }
    return df, holdings_summary_df, meta

st.sidebar.title("US Monthly & Quarterly Dividend Engine")
st.sidebar.caption("Institutional Nigeria Edition | Bamboo / Raenest / Trove / Chaka")
avail_cash = st.sidebar.number_input("Available Cash to Deploy ($ USD)", min_value=5.0, max_value=100000.0, value=50.0, step=5.0)
reserve_pct = st.sidebar.slider("Opportunistic Dip Cash Reserve (%)", min_value=0, max_value=25, value=10, step=5)
payout_sleeve = st.sidebar.selectbox("Payout Frequency Buy Filter", ["Monthly Only (Priority)", "Quarterly Only (Phase 2)", "All (Monthly + Quarterly)"])
conc_choice = st.sidebar.selectbox("Fee-Saving Order Concentration", ["1 Ticker (One-by-One Min Fee)", "2 Tickers", "3 Tickers", "All Active Sleeve Tickers"])
max_picks_map = {"1 Ticker (One-by-One Min Fee)": 1, "2 Tickers": 2, "3 Tickers": 3, "All Active Sleeve Tickers": 0}
broker_app = st.sidebar.selectbox("Nigerian US-Stock Broker App", ["Bamboo", "Raenest", "Trove", "Chaka"])

df, holdings_df, meta = build_institutional_dividend_plan(float(avail_cash), float(reserve_pct), payout_sleeve, max_picks_map[conc_choice])
usd_ngn = meta["usd_ngn"]

st.title("US Monthly & Quarterly Dividend Engine ? Ranked 14-Asset Suite")
st.caption(f"Live Yahoo FX: NGN {usd_ngn:,.2f} / $1.00 | Active Sleeve: {payout_sleeve} | Concentration: {conc_choice} | 30% US NRA Tax Adjusted")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Deployable Order Cash", f"${meta['deployable_usd']:,.2f}", f"Reserve: ${meta['reserve_usd']:,.2f} ({reserve_pct}%)")
k2.metric("Post-Buy Portfolio Value", f"${meta['post_total_equity']:,.2f}", f"Existing (All Brokers): ${meta['existing_portfolio_usd']:,.2f}")
k3.metric("Est. Net Annual Dividend", f"${meta['total_net_annual_div_usd']:,.2f}/yr", f"Monthly Avg: ${meta['total_net_monthly_div_usd']:,.2f}/mo")
k4.metric("Portfolio Beta (vs SPY)", f"{meta['portfolio_beta']:.2f}", "Institutional Risk Gauge")

t1, t2, t3, t4 = st.tabs(["1. Ranked Buy Priority", "2. Monthly vs. Quarterly Holdings", "3. Risk & Sector Exposure", f"4. Log {broker_app} Purchase"])
with t1:
    st.subheader(f"Ranked Order Ticket for {broker_app} ({payout_sleeve} | {conc_choice})")
    cols = ["Rank", "Sleeve_Rank", "Ticker", "Company", "Payout", "Action", "Quality_Score", "Live_Price_USD", "EMA50_USD", "RSI_14", "Gross_Yield_Pct", "Net_Yield_After_30pct_Tax", "Buy_Order_USD", "Buy_Order_NGN", "Fractional_Shares"]
    st.dataframe(df[cols], width="stretch")
with t2:
    if not holdings_df.empty:
        c_m, c_q = st.columns(2)
        with c_m:
            st.subheader("Phase 1: Monthly Dividend Holdings (12x/Yr)")
            m_hold = holdings_df[holdings_df["Payout"] == "Monthly"]
            st.dataframe(m_hold, width="stretch")
        with c_q:
            st.subheader("Phase 2: Quarterly Dividend Holdings (4x/Yr)")
            q_hold = holdings_df[holdings_df["Payout"] == "Quarterly"]
            st.dataframe(q_hold, width="stretch")
    w_melt = df.melt(id_vars="Ticker", value_vars=["Current_Wt_Pct", "Post_Buy_Wt_Pct", "Target_Wt_Pct"], var_name="Allocation", value_name="Weight_Pct")
    st.plotly_chart(px.bar(w_melt, x="Ticker", y="Weight_Pct", color="Allocation", barmode="group", title="Current vs. Post-Buy vs. Target Allocation (%)"), width="stretch")
with t3:
    sec_df = df.groupby("Sector", as_index=False)["Post_Buy_Wt_Pct"].sum()
    st.plotly_chart(px.pie(sec_df, names="Sector", values="Post_Buy_Wt_Pct", title="Post-Buy Asset Class & Sector Diversification (%)"), width="stretch")
    st.dataframe(df[["Ticker", "Payout", "Sector", "Ann_Vol_Pct", "Max_DD_Pct", "Beta", "Quality_Score"]], width="stretch")
with t4:
    with st.form("log_us_buy"):
        c1, c2, c3 = st.columns(3)
        t_sel = c1.selectbox(f"US Ticker Bought on {broker_app}", list(DIVIDEND_UNIVERSE.keys()))
        default_px = float(next(iter(df[df["Ticker"] == t_sel]["Live_Price_USD"]), 50.0))
        sh_in = c2.number_input("Fractional Shares Bought", min_value=0.000001, value=0.100000, step=0.01, format="%.6f")
        px_in = c3.number_input("Actual Fill Price ($ USD)", min_value=1.0, value=default_px, step=0.10)
        if st.form_submit_button(f"Save Real {broker_app} Purchase to Ledger"):
            save_real_purchase(t_sel, broker_app, float(sh_in), float(px_in))
            st.cache_data.clear()
            st.success(f"Recorded {sh_in:.6f} shares of {t_sel} @ ${px_in:.2f} via {broker_app}!")
            st.rerun()
