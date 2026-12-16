"""Unified Streamlit Cloud Entrypoint ? Public Client Desk vs. Private Owner Portfolio."""
import os
import runpy
import streamlit as st
from institutional_app import render_institutional_desk

st.set_page_config(page_title="Institutional Dividend Income Research Platform", layout="wide")

st.sidebar.title("Workspace Mode")
desk_mode = st.sidebar.radio(
    "Select Desk",
    [
        "Institutional Research Platform (Public / Client)",
        "My Personal Portfolio (Bamboo & Raenest)",
    ],
    index=0,
)
st.sidebar.divider()

if desk_mode == "Institutional Research Platform (Public / Client)":
    render_institutional_desk(show_personal_ledger=False, configure_page=False)
else:
    owner_pin = os.getenv("OWNER_PORTFOLIO_PIN", "").strip()
    if owner_pin:
        entered = st.sidebar.text_input("Owner Access PIN", type="password")
        if entered != owner_pin:
            st.info("Enter OWNER_PORTFOLIO_PIN in the sidebar to view private Bamboo & Raenest holdings.")
            st.stop()
    view_choice = st.sidebar.radio(
        "Personal View",
        ["Broker Sync & Order Tickets", "Reconcile Holdings vs. Institutional Model"],
        index=0,
    )
    if view_choice == "Reconcile Holdings vs. Institutional Model":
        render_institutional_desk(show_personal_ledger=True, configure_page=False)
    else:
        runpy.run_path("personal_broker_app.py", run_name="__main__")
