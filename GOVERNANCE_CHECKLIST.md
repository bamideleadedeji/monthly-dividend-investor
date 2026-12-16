# Governance Checklist ? Institutional Dividend Income Research Platform

Feature development is frozen during the 90?120 day empirical validation window.
Before any recommendation can be approved for real capital, every gate below must pass.
If any gate fails, the platform must output: `Recommendation Status: HOLD ? Governance Incomplete`.

- [ ] Live price available (`LIVE_PRICE`)
- [ ] Live dividend available (`LIVE_DIVS_365D`)
- [ ] Live volatility available (`REALIZED_VOL_1Y`)
- [ ] Provenance complete (`Source`, `Method`, `Lookback`, `Updated_UTC`)
- [ ] Missing data disclosed (`NaN` / `Unavailable`, never guessed)
- [ ] No investment-critical hard coding in the active scoring path
- [ ] Portfolio limits respected (position cap & drift band)
- [ ] Cash reserve respected
- [ ] Audit log updated (`wallet_payout_audit_log.csv`)
- [ ] Recommendation explainable (explicit measured reasons)
- [ ] Governance PASS (zero failed checks above)
