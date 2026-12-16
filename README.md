# US Monthly Dividend Engine — Institutional Portfolio & Dip-Buy Suite (Nigeria Edition)

**100% Live US Monthly Dividend & Fractional Accumulation Engine** engineered for Nigerian investors using **Bamboo**, **Trove**, and **Chaka**.

## Live Dashboard
* **Streamlit Cloud App:** https://streamlit.app

## Core Institutional Features
1. **Trailing 12-Month Cash Dividend Yields (`30%` US NRA Tax Adjusted):** Pulls real historical cash distributions via `yfinance` and applies the `30%` US Non-Resident Alien dividend withholding tax for Nigerian residents.
2. **Dynamic Dip-Buy & Quality Scoring (`0–100`):** Ranks **`JEPQ`**, **`JEPI`**, **`SCHD`**, **`O`**, **`ADC`**, **`STAG`**, **`LTC`**, and **`MAIN`** using live `RSI(14)` pullbacks, `EMA50` discounts, trailing after-tax yield, and annualized volatility.
3. **Adaptive Available Cash & `10%` Opportunistic Cash Reserve:** Automatically holds `10%` dry powder (`90%` deployable) and scales fractional dollar/Naira order tickets dynamically using live Yahoo Finance `NGN=X` exchange rates.
4. **Target-Weight Rebalancing & Risk Analytics:** Tracks `Current` vs. `Post-Buy` vs. `Target` weights, `Portfolio Beta (vs SPY)`, `Max Drawdown %`, and sector diversification across Covered-Call ETFs, Dividend Growth ETFs, REITs, and Private Credit BDCs.
5. **Hands-Free Bamboo Gmail IMAP Fill Sync:** Automatically parses Bamboo `"Order Filled!"` emails after US market close (`10:15 PM WAT` / `21:15 UTC`) and updates `my_us_holdings.csv`.

## Institutional Dividend Income Research Platform (`src/institutional_income_platform.py`)
* Covers 25 US **Monthly** and **Quarterly** (`JAJO`, `FMAN`, `MJSD`) dividend equities, REITs, BDCs, covered-call ETFs, utilities, and short-duration Treasuries with explicit **30% US W-8BEN** non-resident withholding tax modeling.
* Classifies 8 macro regimes (`Expansion`, `Recovery`, `Slowdown`, `Recession`, `High Inflation`, `Disinflation`, `Risk-On`, `Risk-Off`), runs a 10-strategy competition separating the **Research Winner** from the **Production Winner**, smooths 12-month after-tax cash flows, and outputs an auditable **Investment Committee Brief**.
* Launch the institutional desk with `streamlit run institutional_app.py` (while keeping the original broker sync in `app.py`).
