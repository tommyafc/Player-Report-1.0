"""Onesto Analisi - web app (Streamlit): presentazione, generatore di report, esplora giocatori."""
import streamlit as st

st.set_page_config(page_title="Onesto Analisi", page_icon="⚽", layout="wide")

pages = [
    st.Page("views/view_home.py", title="Presentazione", icon="🏠", default=True),
    st.Page("views/view_report.py", title="Report giocatore", icon="📄"),
    st.Page("views/view_live.py", title="Report interattivi", icon="📊"),
    st.Page("views/view_explorer.py", title="Esplora giocatori", icon="🔎"),
]
st.navigation(pages).run()
