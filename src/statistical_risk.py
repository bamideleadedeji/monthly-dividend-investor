"""Sprint 2: Measured 252-day covariance, correlation, rolling beta & tail risk.

Zero heuristic multipliers: every metric is computed directly from aligned
adjusted daily total returns downloaded from Yahoo Finance (yfinance).
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

TRADING_DAYS = 252

def fetch_aligned_total_returns(
    tickers: list[str],
    benchmark: str = "SPY",
    period: str = "1y",
) -> tuple[pd.DataFrame, pd.Series]:
    """Downloads auto-adjusted daily closes and returns aligned asset & benchmark returns."""
    import yfinance as yf

    clean_tkrs = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    all_syms = clean_tkrs + ([benchmark] if benchmark not in clean_tkrs else [])
    raw = yf.download(all_syms, period=period, auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        return pd.DataFrame(), pd.Series(dtype=float)

    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    closes = closes.copy()
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    rets = closes.pct_change().dropna(how="all")

    bench_ret = rets[benchmark].dropna() if benchmark in rets.columns else pd.Series(dtype=float)
    asset_cols = [t for t in clean_tkrs if t in rets.columns]
    asset_rets = rets[asset_cols].dropna(axis=1, thresh=60).dropna(how="any")
    if not bench_ret.empty and not asset_rets.empty:
        common = asset_rets.index.intersection(bench_ret.index)
        asset_rets = asset_rets.loc[common]
        bench_ret = bench_ret.loc[common]
    return asset_rets, bench_ret

def compute_covariance_and_correlation(asset_rets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns annualized sample covariance matrix (252d) and Pearson correlation matrix."""
    if asset_rets.empty or len(asset_rets) < 30:
        return pd.DataFrame(), pd.DataFrame()
    return asset_rets.cov(ddof=1) * TRADING_DAYS, asset_rets.corr()

def compute_rolling_betas(
    asset_rets: pd.DataFrame,
    bench_ret: pd.Series,
    window: int = 63,
) -> pd.DataFrame:
    """Computes full-sample OLS beta and latest rolling-window OLS beta vs. benchmark."""
    rows = []
    bench_var_full = float(bench_ret.var(ddof=1)) if len(bench_ret) >= 30 else np.nan
    for tkr in asset_rets.columns:
        s = asset_rets[tkr]
        full_beta = (
            round(float(s.cov(bench_ret) / bench_var_full), 3)
            if pd.notna(bench_var_full) and bench_var_full > 0
            else np.nan
        )
        roll_cov = s.rolling(window).cov(bench_ret)
        roll_var = bench_ret.rolling(window).var(ddof=1)
        roll_series = (roll_cov / roll_var.replace(0.0, np.nan)).dropna()
        latest_roll = round(float(roll_series.iloc[-1]), 3) if not roll_series.empty else np.nan
        rows.append({
            "Ticker": tkr,
            "Observations": int(len(s)),
            "Full_252D_Beta": full_beta,
            f"Rolling_{window}D_Beta": latest_roll,
        })
    return pd.DataFrame(rows)

def evaluate_portfolio_measured_risk(
    weights: dict[str, float],
    asset_rets: pd.DataFrame,
    bench_ret: pd.Series,
) -> dict[str, object]:
    """Computes exact covariance volatility, tracking error, VaR 95%, CVaR 95%, and max drawdown."""
    valid = {k: float(v) for k, v in weights.items() if k in asset_rets.columns and float(v) > 0}
    if not valid or len(asset_rets) < 30:
        return {"status": "INSUFFICIENT_RETURN_HISTORY"}

    cols = list(valid.keys())
    w_vec = np.array([valid[c] for c in cols], dtype=float)
    w_vec = w_vec / w_vec.sum()

    cov_ann = asset_rets[cols].cov(ddof=1).to_numpy() * TRADING_DAYS
    port_vol_ann = float(math.sqrt(max(0.0, float(w_vec @ cov_ann @ w_vec))))

    port_daily = pd.Series(asset_rets[cols].to_numpy() @ w_vec, index=asset_rets.index)
    active_daily = (port_daily - bench_ret).dropna()
    tracking_err_ann = float(active_daily.std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(active_daily) >= 30 else np.nan

    q05 = float(np.quantile(port_daily, 0.05))
    tail = port_daily[port_daily <= q05]
    cvar_daily = float(tail.mean()) if not tail.empty else q05

    wealth = (1.0 + port_daily).cumprod()
    dd = wealth / wealth.cummax() - 1.0
    max_dd = float(dd.min())

    return {
        "observations": int(len(port_daily)),
        "start_date": str(port_daily.index[0].date()),
        "end_date": str(port_daily.index[-1].date()),
        "cov_ann_vol_pct": round(port_vol_ann * 100.0, 2),
        "tracking_error_ann_pct": round(tracking_err_ann * 100.0, 2) if pd.notna(tracking_err_ann) else None,
        "var_95_daily_pct": round(abs(q05) * 100.0, 2),
        "cvar_95_daily_pct": round(abs(cvar_daily) * 100.0, 2),
        "var_95_ann_equiv_pct": round(abs(q05) * math.sqrt(TRADING_DAYS) * 100.0, 2),
        "cvar_95_ann_equiv_pct": round(abs(cvar_daily) * math.sqrt(TRADING_DAYS) * 100.0, 2),
        "realized_max_dd_pct": round(abs(max_dd) * 100.0, 2),
        "method": "Sample covariance (ddof=1, 252d) & empirical 5% tail (historical VaR/ES)",
    }
