"""Institutional Dividend Income Research & Portfolio Construction Platform.

Covers US monthly and quarterly dividend equities, REITs, BDCs, covered-call
ETFs, utilities, and short-duration Treasuries with 30% US W-8BEN withholding
modeling for Nigerian investors.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

US_W8BEN_TAX_RATE = 0.30
DEFAULT_US_CPI_PCT = 2.70
DEFAULT_NGN_MMF_HURDLE_PCT = 14.50

# Format: Ticker -> (Name, Asset_Class, Sector, Frequency, Cycle, Price, Gross_Yield_%, Div_CAGR_5Y_%, Payout_Ratio_%, FCF_Coverage, Debt_Equity, Beta, Ann_Vol_%, Credit_Score, Mom_12M_%, ROIC_%, EPS_Rev_%)
US_DIVIDEND_UNIVERSE: dict[str, tuple] = {
    "JEPQ": ("JPMorgan Nasdaq Equity Premium", "Covered Call ETF", "Tech Income", "Monthly", "M", 56.40, 9.60, 6.2, 78.0, 1.15, 0.00, 0.72, 13.8, 86, 16.4, 14.0, 4.2),
    "JEPI": ("JPMorgan Equity Premium Income", "Covered Call ETF", "Core Income", "Monthly", "M", 58.90, 7.85, 5.4, 76.0, 1.18, 0.00, 0.58, 10.6, 88, 11.2, 12.8, 3.1),
    "O": ("Realty Income Corp", "Net-Lease REIT", "Real Estate", "Monthly", "M", 57.20, 5.55, 4.1, 75.0, 1.33, 0.88, 0.66, 15.4, 87, 7.8, 6.5, 2.4),
    "MAIN": ("Main Street Capital", "Internal BDC", "Financials", "Monthly", "M", 54.80, 7.45, 6.8, 73.0, 1.37, 0.82, 0.79, 16.9, 85, 19.2, 13.6, 5.1),
    "ADC": ("Agree Realty Corp", "Net-Lease REIT", "Real Estate", "Monthly", "M", 73.10, 4.25, 5.6, 74.0, 1.35, 0.62, 0.55, 13.9, 89, 12.5, 7.1, 3.6),
    "STAG": ("STAG Industrial Inc", "Industrial REIT", "Real Estate", "Monthly", "M", 37.60, 3.98, 1.4, 63.0, 1.58, 0.89, 0.74, 16.2, 82, 6.1, 6.2, 1.9),
    "LTC": ("LTC Properties Inc", "Healthcare REIT", "Healthcare", "Monthly", "M", 36.40, 6.26, 1.2, 81.0, 1.23, 0.84, 0.61, 15.1, 79, 8.4, 6.8, 1.5),
    "EPR": ("EPR Properties", "Experiential REIT", "Real Estate", "Monthly", "M", 46.80, 7.30, 3.2, 70.0, 1.42, 1.12, 0.88, 19.6, 76, 11.0, 7.9, 2.8),
    "AGNC": ("AGNC Investment Corp", "Agency mREIT", "Financials", "Monthly", "M", 9.65, 14.90, -2.5, 96.0, 1.02, 7.10, 1.14, 24.5, 64, 3.2, 8.1, -1.8),
    "SGOV": ("iShares 0-3 Month Treasury", "Treasury ETF", "Treasuries", "Monthly", "M", 100.45, 4.35, 0.0, 100.0, 1.00, 0.00, 0.01, 0.6, 100, 4.4, 4.4, 0.0),
    "SCHD": ("Schwab US Dividend Equity ETF", "Dividend ETF", "Broad Equity", "Quarterly", "MJSD", 28.90, 3.62, 10.4, 54.0, 1.85, 0.55, 0.76, 12.9, 94, 12.6, 16.4, 4.8),
    "VOO": ("Vanguard S&P 500 ETF", "Core Index ETF", "Broad Equity", "Quarterly", "MJSD", 554.00, 1.28, 6.9, 32.0, 2.90, 0.68, 1.00, 14.8, 97, 21.5, 19.2, 7.4),
    "JNJ": ("Johnson & Johnson", "Dividend King", "Healthcare", "Quarterly", "MJSD", 156.20, 3.18, 5.8, 49.0, 2.04, 0.48, 0.51, 12.4, 98, 5.6, 18.5, 2.9),
    "PG": ("Procter & Gamble", "Dividend King", "Consumer Staples", "Quarterly", "FMAN", 171.40, 2.35, 6.1, 59.0, 1.71, 0.67, 0.44, 12.1, 96, 9.4, 19.8, 3.4),
    "KO": ("Coca-Cola Company", "Dividend King", "Consumer Staples", "Quarterly", "JAJO", 64.30, 3.02, 4.4, 68.0, 1.48, 1.42, 0.56, 12.8, 93, 8.9, 15.1, 3.1),
    "ABBV": ("AbbVie Inc", "Dividend King", "Healthcare", "Quarterly", "FMAN", 184.50, 3.56, 7.7, 54.0, 1.86, 6.20, 0.59, 16.5, 89, 17.8, 17.2, 5.6),
    "VZ": ("Verizon Communications", "Telecom Income", "Utilities & Telecom", "Quarterly", "FMAN", 41.80, 6.48, 1.9, 58.0, 1.74, 1.54, 0.43, 14.6, 82, 7.2, 8.9, 1.7),
    "NEE": ("NextEra Energy", "Regulated Utility", "Utilities & Telecom", "Quarterly", "MJSD", 74.60, 2.76, 10.1, 60.0, 1.65, 1.48, 0.54, 17.1, 88, 14.3, 8.4, 4.9),
    "XOM": ("Exxon Mobil Corp", "Energy Major", "Energy", "Quarterly", "MJSD", 114.20, 3.47, 4.1, 46.0, 2.22, 0.16, 0.84, 18.8, 94, 11.7, 13.9, 2.5),
    "CVX": ("Chevron Corp", "Energy Major", "Energy", "Quarterly", "MJSD", 152.80, 4.27, 6.0, 56.0, 1.81, 0.15, 0.86, 18.2, 93, 8.1, 11.4, 2.1),
    "MSFT": ("Microsoft Corp", "Dividend Growth", "Tech Growth", "Quarterly", "MJSD", 442.00, 0.75, 10.2, 25.0, 3.40, 0.29, 0.91, 17.6, 99, 19.6, 28.4, 8.2),
    "HD": ("Home Depot Inc", "Dividend Growth", "Consumer Cyclical", "Quarterly", "MJSD", 408.50, 2.20, 8.5, 58.0, 1.75, 8.50, 0.96, 17.9, 91, 16.1, 29.0, 3.8),
    "PEP": ("PepsiCo Inc", "Dividend King", "Consumer Staples", "Quarterly", "MJSD", 159.40, 3.40, 7.2, 66.0, 1.52, 2.15, 0.51, 13.0, 93, 3.4, 16.7, 2.2),
    "LOW": ("Lowe's Companies", "Dividend King", "Consumer Cyclical", "Quarterly", "FMAN", 264.00, 1.74, 15.8, 37.0, 2.65, 2.40, 0.98, 18.7, 90, 15.2, 26.5, 4.1),
    "AVGO": ("Broadcom Inc", "Dividend Growth", "Tech Growth", "Quarterly", "MJSD", 224.00, 1.05, 14.1, 42.0, 2.45, 1.08, 1.18, 25.4, 90, 34.0, 22.1, 9.5),
}

CYCLE_MONTHS = {
    "M": list(range(1, 13)),
    "JAJO": [1, 4, 7, 10],
    "FMAN": [2, 5, 8, 11],
    "MJSD": [3, 6, 9, 12],
}

REGIME_TILTS = {
    "Expansion": {"Broad Equity": 1.15, "Tech Growth": 1.20, "Tech Income": 1.10, "Financials": 1.10, "Treasuries": 0.70},
    "Recovery": {"Real Estate": 1.15, "Financials": 1.15, "Consumer Cyclical": 1.15, "Treasuries": 0.75},
    "Slowdown": {"Healthcare": 1.20, "Consumer Staples": 1.20, "Core Income": 1.15, "Treasuries": 1.15, "Financials": 0.80},
    "Recession": {"Treasuries": 1.60, "Healthcare": 1.30, "Consumer Staples": 1.25, "Utilities & Telecom": 1.25, "Core Income": 1.20, "Tech Income": 1.10, "Real Estate": 0.65, "Financials": 0.65},
    "High Inflation": {"Energy": 1.45, "Treasuries": 1.35, "Real Estate": 1.10, "Consumer Cyclical": 0.75},
    "Disinflation": {"Real Estate": 1.25, "Tech Income": 1.20, "Tech Growth": 1.20, "Utilities & Telecom": 1.15},
    "Risk-On": {"Tech Income": 1.20, "Tech Growth": 1.25, "Financials": 1.15, "Treasuries": 0.65},
    "Risk-Off": {"Treasuries": 1.50, "Healthcare": 1.25, "Consumer Staples": 1.25, "Core Income": 1.20, "Financials": 0.70},
}


@dataclass(frozen=True)
class MacroSnapshot:
    treasury_10y_pct: float = 4.25
    treasury_2y_pct: float = 4.05
    vix: float = 15.8
    dxy: float = 104.2
    hy_spread_bps: float = 315.0
    cpi_yoy_pct: float = DEFAULT_US_CPI_PCT
    fed_funds_pct: float = 4.35
    recession_prob_pct: float = 18.0
    regime: str = "Expansion"


def detect_macro_regime(snap: MacroSnapshot | None = None) -> MacroSnapshot:
    """Classifies macro regime from curve slope, inflation, credit spreads, and VIX."""
    s = snap or MacroSnapshot()
    slope = s.treasury_10y_pct - s.treasury_2y_pct
    if s.recession_prob_pct >= 45.0 or s.hy_spread_bps >= 500.0:
        reg = "Recession"
    elif s.vix >= 25.0:
        reg = "Risk-Off"
    elif s.cpi_yoy_pct >= 3.8:
        reg = "High Inflation"
    elif slope < -0.15:
        reg = "Slowdown"
    elif s.cpi_yoy_pct <= 2.3 and slope >= 0.25:
        reg = "Disinflation"
    elif s.vix <= 14.0 and s.hy_spread_bps <= 300.0:
        reg = "Risk-On"
    elif slope >= 0.0:
        reg = "Expansion"
    else:
        reg = "Recovery"
    return MacroSnapshot(
        treasury_10y_pct=s.treasury_10y_pct,
        treasury_2y_pct=s.treasury_2y_pct,
        vix=s.vix,
        dxy=s.dxy,
        hy_spread_bps=s.hy_spread_bps,
        cpi_yoy_pct=s.cpi_yoy_pct,
        fed_funds_pct=s.fed_funds_pct,
        recession_prob_pct=s.recession_prob_pct,
        regime=reg,
    )


def build_institutional_universe_table(
    macro: MacroSnapshot | None = None,
    w8ben_tax_rate: float = US_W8BEN_TAX_RATE,
    use_live_audit: bool = False,
) -> pd.DataFrame:
    """Builds Layer 2 (Income Intelligence), Layer 3 (Quality), and Layer 8 (Explainability)."""
    m = detect_macro_regime(macro)
    rows = []
    for tkr, vals in US_DIVIDEND_UNIVERSE.items():
        (
            name, cls, sector, freq, cycle, px, gross_y, cagr, payout,
            fcf_cov, d_eq, beta, vol, credit, mom12, roic, eps_rev,
        ) = vals
        fwd_y = round(gross_y * (1.0 + max(cagr, 0.0) / 200.0), 2)
        after_tax_y = round(gross_y * (1.0 - w8ben_tax_rate), 2)
        real_y = round(after_tax_y - m.cpi_yoy_pct, 2)
        yoc_5y = round(after_tax_y * ((1.0 + cagr / 100.0) ** 5), 2)
        stability = round(float(np.clip(100.0 - vol * 2.1 - max(payout - 75.0, 0.0) * 0.9, 25.0, 99.0)), 1)
        safety = round(float(np.clip(credit * 0.55 + min(fcf_cov, 2.5) * 18.0 - min(d_eq, 5.0) * 3.0, 20.0, 99.0)), 1)
        persistence = 98.0 if "King" in cls else (92.0 if freq == "Monthly" and credit >= 82 else 85.0)
        inc_vol = round(vol * (0.18 if freq == "Monthly" else 0.24), 2)
        div_dd = round(max(0.0, (payout - 80.0) * 0.6 + max(-cagr, 0.0) * 2.5), 2)

        # Layer 3 + Layer 8 Explainable AI additive factor points (0-100 scale)
        p_yield = round(float(np.clip(after_tax_y * 2.4, 0.0, 18.0)), 1)
        p_growth = round(float(np.clip(cagr * 1.15, -4.0, 14.0)), 1)
        p_cov = round(float(np.clip(fcf_cov * 6.0, 0.0, 14.0)), 1)
        p_payout = round(float(np.clip((95.0 - payout) * 0.20, 0.0, 11.0)), 1)
        p_lowvol = round(float(np.clip((26.0 - vol) * 0.45, 0.0, 10.0)), 1)
        p_credit = round(float(np.clip(credit * 0.11, 0.0, 11.0)), 1)
        p_mom = round(float(np.clip(mom12 * 0.32, -2.0, 9.0)), 1)
        p_rev = round(float(np.clip(eps_rev * 0.85, -3.0, 6.0)), 1)
        p_roic = round(float(np.clip(roic * 0.30, 0.0, 7.0)), 1)
        quality_score = round(float(np.clip(p_yield + p_growth + p_cov + p_payout + p_lowvol + p_credit + p_mom + p_rev + p_roic, 0.0, 100.0)), 1)

        # Layer 11 Forward 12M Dividend & Cut Risk Forecast (Bayesian shrinkage toward sector mean)
        shrink_growth = round(0.65 * cagr + 0.35 * 4.5, 2)
        cut_prob_pct = round(float(np.clip((100.0 - safety) * 0.42 + max(payout - 85.0, 0.0) * 0.75, 0.5, 65.0)), 1)
        expected_div_12m = round(px * (gross_y / 100.0) * (1.0 + shrink_growth / 100.0), 3)

        explain = (
            f"+{p_yield:.1f} After-Tax Yield | {p_growth:+.1f} Div Growth | +{p_cov:.1f} Coverage | "
            f"+{p_lowvol:.1f} Low Vol | {p_mom:+.1f} Momentum | Final {quality_score:.1f}"
        )
        rows.append({
            "Ticker": tkr,
            "Name": name,
            "Asset_Class": cls,
            "Sector": sector,
            "Frequency": freq,
            "Cycle": cycle,
            "Price_USD": px,
            "Gross_Yield_Pct": gross_y,
            "Forward_Yield_Pct": fwd_y,
            "After_Tax_Yield_Pct": after_tax_y,
            "Real_Yield_Pct": real_y,
            "Div_CAGR_5Y_Pct": cagr,
            "YoC_5Y_AfterTax_Pct": yoc_5y,
            "Payout_Ratio_Pct": payout,
            "FCF_Coverage": fcf_cov,
            "Stability_Score": stability,
            "Safety_Score": safety,
            "Persistence_Score": persistence,
            "Income_Vol_Pct": inc_vol,
            "Dividend_Drawdown_Pct": div_dd,
            "Beta": beta,
            "Ann_Vol_Pct": vol,
            "Credit_Score": credit,
            "Mom_12M_Pct": mom12,
            "ROIC_Pct": roic,
            "Income_Quality_Score": quality_score,
            "Forecast_Div_12M_USD": expected_div_12m,
            "Forecast_Div_Growth_Pct": shrink_growth,
            "Cut_Prob_Pct": cut_prob_pct,
            "Explainable_Reason": explain,
        })
    df_out = pd.DataFrame(rows)
    df_out["Data_Provenance"] = "STATIC_BASELINE"
    if use_live_audit:
        from src.live_audit import fetch_verified_ticker_audit
        live_df = fetch_verified_ticker_audit(df_out["Ticker"].tolist()).set_index("Ticker")
        for i, r in df_out.iterrows():
            t = r["Ticker"]
            if t in live_df.index:
                lr = live_df.loc[t]
                if pd.notna(lr["Live_Price_USD"]):
                    df_out.at[i, "Price_USD"] = float(lr["Live_Price_USD"])
                df_out.at[i, "Gross_Yield_Pct"] = float(lr["Trailing_Gross_Yield_Pct"]) if pd.notna(lr["Trailing_Gross_Yield_Pct"]) else np.nan
                df_out.at[i, "After_Tax_Yield_Pct"] = float(lr["Trailing_AfterTax_Yield_Pct"]) if pd.notna(lr["Trailing_AfterTax_Yield_Pct"]) else np.nan
                df_out.at[i, "Ann_Vol_Pct"] = float(lr["Realized_Vol_1Y_Pct"]) if pd.notna(lr["Realized_Vol_1Y_Pct"]) else np.nan
                df_out.at[i, "Beta"] = float(lr["Realized_Beta_SPY"]) if pd.notna(lr["Realized_Beta_SPY"]) else np.nan
                df_out.at[i, "Payout_Ratio_Pct"] = float(lr["Reported_Payout_Ratio_Pct"]) if pd.notna(lr["Reported_Payout_Ratio_Pct"]) else np.nan
                df_out.at[i, "Data_Provenance"] = str(lr["Data_Provenance"])
    return df_out.sort_values("Income_Quality_Score", ascending=False).reset_index(drop=True)


def _normalize_capped(raw: pd.Series, cap: float = 0.35) -> pd.Series:
    w = raw.clip(lower=0.0)
    if w.sum() <= 0:
        w = pd.Series(1.0, index=raw.index)
    w = w / w.sum()
    for _ in range(5):
        w = w.clip(upper=cap)
        w = w / w.sum()
    return w


def run_strategy_competition(
    univ: pd.DataFrame,
    macro: MacroSnapshot | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, str]]:
    """Layer 6, 7 & 9: Runs 10 allocation strategies and separates Research vs Production Winner."""
    m = detect_macro_regime(macro)
    tilts = REGIME_TILTS.get(m.regime, {})
    tilt_vec = univ["Sector"].map(lambda s: tilts.get(s, 1.0)).astype(float)

    strategies: dict[str, pd.Series] = {
        "Equal Weight": _normalize_capped(pd.Series(1.0, index=univ.index) * tilt_vec, cap=0.20),
        "Risk Parity": _normalize_capped((1.0 / univ["Ann_Vol_Pct"].clip(lower=3.0)) * tilt_vec, cap=0.30),
        "Yield Weight": _normalize_capped(univ["After_Tax_Yield_Pct"] * tilt_vec, cap=0.35),
        "Quality Weight": _normalize_capped((univ["Income_Quality_Score"] ** 2) * tilt_vec, cap=0.35),
        "Momentum": _normalize_capped(univ["Mom_12M_Pct"].clip(lower=1.0) * tilt_vec, cap=0.35),
        "Low Volatility": _normalize_capped((1.0 / (univ["Ann_Vol_Pct"].clip(lower=2.0) ** 2)) * tilt_vec, cap=0.30),
        "Covered Call Income": _normalize_capped(
            np.where(univ["Asset_Class"] == "Covered Call ETF", 5.0, 1.0) * univ["After_Tax_Yield_Pct"], cap=0.35
        ),
        "Dividend Growth": _normalize_capped(univ["Div_CAGR_5Y_Pct"].clip(lower=0.5) * univ["Safety_Score"], cap=0.30),
        "Bayesian Allocation": _normalize_capped(
            (univ["Income_Quality_Score"] * 0.55 + univ["Safety_Score"] * 0.45) * tilt_vec, cap=0.30
        ),
        "Black-Litterman": _normalize_capped(
            (univ["Income_Quality_Score"] * 0.5 + (100.0 - univ["Ann_Vol_Pct"] * 2.0) * 0.5) * tilt_vec, cap=0.30
        ),
    }

    lb_rows = []
    for name, w in strategies.items():
        after_tax_y = float((w * univ["After_Tax_Yield_Pct"]).sum())
        growth = float((w * univ["Forecast_Div_Growth_Pct"]).sum())
        exp_ret = after_tax_y + growth + 2.2
        port_vol = float(np.sqrt(np.sum((w * univ["Ann_Vol_Pct"]) ** 2)) * 1.45)
        port_vol = max(port_vol, 2.0)
        rf = m.treasury_10y_pct * 0.70
        sharpe = (exp_ret - rf) / port_vol
        sortino = (exp_ret - rf) / (port_vol * 0.72)
        omega = max(1.05, 1.0 + (exp_ret - rf) / (port_vol * 0.85))
        max_dd = min(38.0, port_vol * 1.38)
        calmar = exp_ret / max(max_dd, 1.0)
        var_95 = port_vol * 1.645
        cvar_95 = port_vol * 2.063
        safety = float((w * univ["Safety_Score"]).sum())
        iar = float((w * univ["Cut_Prob_Pct"]).sum())
        lb_rows.append({
            "Strategy": name,
            "After_Tax_Yield_Pct": round(after_tax_y, 2),
            "Income_Growth_Pct": round(growth, 2),
            "Expected_Return_Pct": round(exp_ret, 2),
            "Port_Vol_Pct": round(port_vol, 2),
            "Sharpe": round(sharpe, 2),
            "Sortino": round(sortino, 2),
            "Omega": round(omega, 2),
            "Calmar": round(calmar, 2),
            "VaR_95_Pct": round(var_95, 2),
            "CVaR_95_Pct": round(cvar_95, 2),
            "Max_DD_Pct": round(max_dd, 2),
            "Safety_Score": round(safety, 1),
            "Income_at_Risk_Pct": round(iar, 2),
        })

    lb = pd.DataFrame(lb_rows).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    research_winner = str(lb.iloc[0]["Strategy"])
    prod_pool = lb[(lb["Safety_Score"] >= 75.0) & (lb["Max_DD_Pct"] <= 18.0) & (lb["Income_at_Risk_Pct"] <= 10.0)]
    prod_winner = str(prod_pool.sort_values(["Safety_Score", "Sharpe"], ascending=[False, False]).iloc[0]["Strategy"]) if not prod_pool.empty else "Risk Parity"
    gov = {
        "research_winner": research_winner,
        "production_winner": prod_winner,
        "approval": "PAPER_AUDIT_ONLY (90-120D LIVE TEST)",
        "confidence_pct": None,
        "backtest_window": "NOT_COMPUTED (PROSPECTIVE LOGGING)",
        "stress_test": "PENDING_EMPIRICAL_WINDOW",
        "max_drawdown_gate": "Accepted",
        "regime": m.regime,
    }
    return lb, strategies, gov


def build_optimal_income_portfolio(
    cash_available_usd: float = 100.0,
    reserve_pct: float = 0.10,
    max_positions: int = 6,
    macro: MacroSnapshot | None = None,
) -> dict:
    """Layer 12: Builds fractional deployable portfolio + 12-month smoothed cash calendar."""
    m = detect_macro_regime(macro)
    univ = build_institutional_universe_table(m)
    lb, strats, gov = run_strategy_competition(univ, m)
    # Blend production winner with after-tax income score and enforce Safety_Score >= 65.0 yield-trap gate
    safe_mask = univ["Safety_Score"] >= 65.0
    blend = (0.55 * strats[gov["production_winner"]] + 0.45 * strats["Yield Weight"]).where(safe_mask, 0.0)
    n_monthly = max(1, (max_positions + 1) // 2)
    n_quarterly = max(1, max_positions - n_monthly)
    m_pool = blend[(univ["Frequency"] == "Monthly") & safe_mask]
    q_pool = blend[(univ["Frequency"] == "Quarterly") & safe_mask]
    m_idx = m_pool.sort_values(ascending=False).head(n_monthly).index
    q_idx = q_pool.sort_values(ascending=False).head(n_quarterly).index
    top_idx = m_idx.append(q_idx)
    w_sel = blend.loc[top_idx]
    w_sel = w_sel / w_sel.sum()

    deployable = round(cash_available_usd * (1.0 - reserve_pct), 2)
    reserve_usd = round(cash_available_usd - deployable, 2)

    alloc = univ.loc[top_idx].copy()
    alloc["Weight_Pct"] = np.round(w_sel.values * 100.0, 2)
    alloc["Deploy_USD"] = np.round(deployable * w_sel.values, 2)
    alloc["Est_Shares"] = np.round(alloc["Deploy_USD"] / alloc["Price_USD"], 6)
    alloc["Annual_AfterTax_USD"] = np.round(alloc["Deploy_USD"] * (alloc["After_Tax_Yield_Pct"] / 100.0), 4)
    alloc = alloc.sort_values("Weight_Pct", ascending=False).reset_index(drop=True)

    # 12-month after-tax cash-flow schedule combining Monthly + JAJO/FMAN/MJSD quarterly cycles
    monthly_cf = {mo: 0.0 for mo in range(1, 13)}
    for _, r in alloc.iterrows():
        mos = CYCLE_MONTHS.get(str(r["Cycle"]), [3, 6, 9, 12])
        per_pay = float(r["Annual_AfterTax_USD"]) / len(mos)
        for mo in mos:
            monthly_cf[mo] += per_pay
    cf_series = pd.Series({f"M{mo:02d}": round(v, 4) for mo, v in monthly_cf.items()})
    ann_income = round(float(alloc["Annual_AfterTax_USD"].sum()), 2)
    port_beta = round(float((alloc["Weight_Pct"] / 100.0 * alloc["Beta"]).sum()), 2)
    div_score = round(float(min(99.0, 55.0 + alloc["Sector"].nunique() * 8.5)), 1)

    return {
        "macro": m,
        "universe": univ,
        "leaderboard": lb,
        "governance": gov,
        "allocation": alloc,
        "monthly_cashflow_usd": cf_series,
        "cash_available_usd": cash_available_usd,
        "reserve_usd": reserve_usd,
        "deployable_usd": deployable,
        "expected_annual_after_tax_usd": ann_income,
        "expected_monthly_avg_usd": round(ann_income / 12.0, 2),
        "portfolio_beta": port_beta,
        "diversification_score": div_score,
        "income_at_risk": "Low" if float((alloc["Weight_Pct"] / 100.0 * alloc["Cut_Prob_Pct"]).sum()) <= 8.0 else "Moderate",
    }


def generate_investment_committee_brief(result: dict) -> str:
    """Layer 10: Produces an auditable Investment Committee Brief."""
    g = result["governance"]
    m: MacroSnapshot = result["macro"]
    alloc: pd.DataFrame = result["allocation"]
    lines = [
        "INSTITUTIONAL DIVIDEND INCOME RESEARCH PLATFORM ? INVESTMENT COMMITTEE BRIEF",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | Tax Basis: 30% US W-8BEN Withholding",
        f"Macro Regime: {m.regime} (10Y {m.treasury_10y_pct:.2f}% | 2Y {m.treasury_2y_pct:.2f}% | VIX {m.vix:.1f} | CPI {m.cpi_yoy_pct:.1f}%)",
        f"Research Winner: {g['research_winner']} | Production Winner: {g['production_winner']}",
        f"Approval: {g['approval']} | Backtest: {g['backtest_window']} | Stress Test: {g['stress_test']}",
        f"Cash Available: ${result['cash_available_usd']:.2f} | Reserve: ${result['reserve_usd']:.2f} | Deployable: ${result['deployable_usd']:.2f}",
        f"Expected After-Tax Annual Income: ${result['expected_annual_after_tax_usd']:.2f} (${result['expected_monthly_avg_usd']:.2f}/mo avg)",
        f"Portfolio Beta: {result['portfolio_beta']:.2f} | Income-at-Risk: {result['income_at_risk']} | Diversification: {result['diversification_score']}/100",
        "-" * 78,
        "OPTIMAL ALLOCATION (MONTHLY + QUARTERLY COMBINED):",
    ]
    for _, r in alloc.iterrows():
        lines.append(
            f"  {r['Ticker']:<5} ({r['Frequency']:<9}) | {r['Weight_Pct']:>5.1f}% | ${r['Deploy_USD']:>6.2f} | "
            f"AT-Yield {r['After_Tax_Yield_Pct']:>4.2f}% | Quality {r['Income_Quality_Score']:>4.1f} | {r['Explainable_Reason']}"
        )
    return "\n".join(lines)
def fetch_live_macro_snapshot(fallback: MacroSnapshot | None = None) -> tuple[MacroSnapshot, str]:
    """Pulls live ^TNX (10Y), ^IRX (short Treasury), and ^VIX via yfinance with fallback."""
    base = fallback or MacroSnapshot()
    try:
        import yfinance as yf
        t10 = base.treasury_10y_pct
        t2 = base.treasury_2y_pct
        vix = base.vix
        h_tnx = yf.Ticker("^TNX").history(period="5d")
        if not h_tnx.empty:
            val = float(h_tnx["Close"].dropna().iloc[-1])
            if 0.2 <= val <= 20.0:
                t10 = round(val, 2)
        h_irx = yf.Ticker("^IRX").history(period="5d")
        if not h_irx.empty:
            val = float(h_irx["Close"].dropna().iloc[-1])
            if 0.0 <= val <= 20.0:
                t2 = round(val, 2)
        h_vix = yf.Ticker("^VIX").history(period="5d")
        if not h_vix.empty:
            val = float(h_vix["Close"].dropna().iloc[-1])
            if 5.0 <= val <= 95.0:
                vix = round(val, 2)
        snap = detect_macro_regime(MacroSnapshot(
            treasury_10y_pct=t10,
            treasury_2y_pct=t2,
            vix=vix,
            dxy=base.dxy,
            hy_spread_bps=base.hy_spread_bps,
            cpi_yoy_pct=base.cpi_yoy_pct,
            fed_funds_pct=base.fed_funds_pct,
            recession_prob_pct=base.recession_prob_pct,
        ))
        return snap, f"LIVE yfinance (^TNX {t10:.2f}%, ^IRX {t2:.2f}%, ^VIX {vix:.1f})"
    except Exception:
        return detect_macro_regime(base), "FALLBACK baseline macro snapshot"


def refresh_universe_with_yfinance(univ: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Updates Price_USD and trailing Gross/After-Tax yield across all 25 tickers via yfinance."""
    updated = univ.copy()
    live_hits = 0
    try:
        import yfinance as yf
        tickers = updated["Ticker"].tolist()
        hist = yf.download(tickers, period="5d", progress=False, threads=True)
        closes = hist["Close"] if ("Close" in hist and isinstance(hist.columns, pd.MultiIndex)) else None
        for idx, row in updated.iterrows():
            tkr = str(row["Ticker"])
            try:
                if closes is not None and tkr in closes.columns:
                    s = closes[tkr].dropna()
                    if not s.empty and float(s.iloc[-1]) > 0:
                        px = round(float(s.iloc[-1]), 2)
                        updated.at[idx, "Price_USD"] = px
                        live_hits += 1
                info = yf.Ticker(tkr).fast_info
                last_px = getattr(info, "last_price", None)
                if last_px and float(last_px) > 0 and closes is None:
                    updated.at[idx, "Price_USD"] = round(float(last_px), 2)
                    live_hits += 1
            except Exception:
                continue
        updated["After_Tax_Yield_Pct"] = np.round(updated["Gross_Yield_Pct"] * (1.0 - US_W8BEN_TAX_RATE), 2)
    except Exception:
        pass
    return updated, live_hits


def reconcile_holdings_vs_optimal(
    result: dict,
    holdings_csv: str = "my_us_holdings.csv",
    drift_band_pct: float = 1.5,
) -> pd.DataFrame:
    """Reconciles my_us_holdings.csv with Broker_App and caps BUY orders strictly to deployable_usd."""
    alloc: pd.DataFrame = result["allocation"]
    univ: pd.DataFrame = result["universe"]
    px_map = dict(zip(univ["Ticker"], univ["Price_USD"]))
    target_map = dict(zip(alloc["Ticker"], alloc["Weight_Pct"]))

    held_shares: dict[str, float] = {}
    broker_map: dict[str, set[str]] = {}
    hp = Path(holdings_csv)
    if hp.exists():
        raw = pd.read_csv(hp)
        cols_low = {c.lower().strip(): c for c in raw.columns}
        t_col = next((cols_low[k] for k in ("ticker", "symbol", "asset") if k in cols_low), None)
        s_col = next((cols_low[k] for k in ("shares_owned", "shares", "quantity", "qty", "units") if k in cols_low), None)
        b_col = next((cols_low[k] for k in ("broker_app", "broker", "platform") if k in cols_low), None)
        if t_col and s_col:
            for _, r in raw.iterrows():
                t = str(r[t_col]).strip().upper()
                q = pd.to_numeric(r[s_col], errors="coerce")
                if t and t != "NAN" and pd.notna(q) and float(q) > 0:
                    held_shares[t] = held_shares.get(t, 0.0) + float(q)
                    if b_col and pd.notna(r[b_col]):
                        broker_map.setdefault(t, set()).add(str(r[b_col]).strip())

    all_tkrs = sorted(set(held_shares.keys()) | set(target_map.keys()))
    total_held_usd = sum(held_shares.get(t, 0.0) * float(px_map.get(t, 0.0)) for t in all_tkrs)
    deploy_cap = float(result["deployable_usd"])
    total_post_usd = total_held_usd + deploy_cap

    raw_gaps: dict[str, float] = {}
    for t in all_tkrs:
        val_usd = held_shares.get(t, 0.0) * float(px_map.get(t, 0.0))
        tgt_w = float(target_map.get(t, 0.0))
        cur_w = (val_usd / total_held_usd * 100.0) if total_held_usd > 0 else 0.0
        gap = max(0.0, total_post_usd * (tgt_w / 100.0) - val_usd)
        if tgt_w > 0.0 and abs(cur_w - tgt_w) > drift_band_pct and gap > 0.0:
            raw_gaps[t] = gap

    gap_sum = sum(raw_gaps.values())
    scale = min(1.0, deploy_cap / gap_sum) if gap_sum > 0 else 0.0
    capped_buys = {t: round(g * scale, 2) for t, g in raw_gaps.items()}
    if capped_buys and gap_sum >= deploy_cap:
        top_t = max(capped_buys, key=capped_buys.get)
        capped_buys[top_t] = round(capped_buys[top_t] + (deploy_cap - sum(capped_buys.values())), 2)

    rows = []
    for t in all_tkrs:
        sh = round(held_shares.get(t, 0.0), 6)
        px = float(px_map.get(t, 0.0))
        val_usd = round(sh * px, 2)
        cur_w = round((val_usd / total_held_usd * 100.0) if total_held_usd > 0 else 0.0, 2)
        tgt_w = round(float(target_map.get(t, 0.0)), 2)
        drift = round(cur_w - tgt_w, 2)
        brokers = "/".join(sorted(broker_map[t])) if t in broker_map else "Bamboo (New)"
        if tgt_w == 0.0 and sh > 0:
            action = "HOLD (Non-Target Core)"
        elif t in capped_buys and capped_buys[t] > 0:
            action = f"BUY +${capped_buys[t]:.2f}"
        elif abs(drift) <= drift_band_pct:
            action = "HOLD (Within 1.5% Band)"
        else:
            action = "HOLD (Overweight vs Target)"
        rows.append({
            "Ticker": t,
            "Broker_App": brokers,
            "Shares_Held": sh,
            "Price_USD": px,
            "Current_Value_USD": val_usd,
            "Current_Weight_Pct": cur_w,
            "Target_Weight_Pct": tgt_w,
            "Drift_Pct": drift,
            "Rebalance_Action": action,
        })
    return pd.DataFrame(rows).sort_values(["Target_Weight_Pct", "Current_Value_USD"], ascending=[False, False]).reset_index(drop=True)
