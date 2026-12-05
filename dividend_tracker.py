import os
import calendar
import pandas as pd

NGN_PER_USD = 1360.50
PAYOUT_META = {
    "JEPQ": ("Monthly", [1,2,3,4,5,6,7,8,9,10,11,12], 8.34),
    "MAIN": ("Monthly", [1,2,3,4,5,6,7,8,9,10,11,12], 5.19),
    "LTC":  ("Monthly", [1,2,3,4,5,6,7,8,9,10,11,12], 3.70),
    "VOO":  ("Quarterly", [3,6,9,12], 0.88),
    "XOM":  ("Quarterly", [3,6,9,12], 2.35),
}

def run_tracker(csv_path: str = "my_us_holdings.csv") -> None:
    if not os.path.exists(csv_path):
        print(f"Missing {csv_path}")
        return
    df = pd.read_csv(csv_path)
    rows = []
    monthly_usd = {m: 0.0 for m in range(1, 13)}
    monthly_names = {m: [] for m in range(1, 13)}

    for _, r in df.iterrows():
        tkr = str(r["Ticker"]).strip().upper()
        sh = float(r["Shares_Owned"])
        cost = float(r["Avg_Cost_USD"])
        basis = sh * cost
        freq, months, net_yld = PAYOUT_META.get(tkr, ("Quarterly", [3,6,9,12], 2.0))
        ann_usd = basis * (net_yld / 100.0)
        mo_usd = ann_usd / 12.0
        rows.append({
            "Ticker": tkr, "Broker": r["Broker_App"], "Shares": f"{sh:.8f}",
            "Cost_Basis_USD": f"${basis:,.2f}", "Net_Yield": f"{net_yld:.2f}%",
            "Net_Annual_USD": f"${ann_usd:,.4f}", "Avg_Monthly_USD": f"${mo_usd:,.4f}"
        })
        for m in months:
            monthly_usd[m] += ann_usd / len(months)
            monthly_names[m].append(tkr)

    print("=" * 78)
    print("MONTHLY DIVIDEND INVESTOR — CONSOLIDATED BAMBOO HOLDINGS (NET OF 30% TAX)")
    print("=" * 78)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n12-MONTH PROJECTED PAYOUT SCHEDULE:")
    cal = [{"Month": calendar.month_abbr[m], "Net_USD": f"${monthly_usd[m]:,.4f}", "Net_NGN": f"NGN {monthly_usd[m]*NGN_PER_USD:,.2f}", "Tickers": ", ".join(monthly_names[m])} for m in range(1, 13)]
    print(pd.DataFrame(cal).to_string(index=False))

if __name__ == "__main__":
    run_tracker()
