"""Onesto Analisi - web app (Streamlit): le pagine vengono cercate in views/ (o nella radice) in base al nome del file."""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Onesto Analisi", page_icon="⚽", layout="wide")

BASE = Path(__file__).parent
FILES = sorted(p for d in (BASE / "views", BASE) if d.is_dir() for p in d.glob("*.py")
               if p.name != "app.py" and not any(x in p.name for x in ("service", "common", "player_report")))


def find(keys, exclude=()):
    for p in FILES:
        n = p.name.lower()
        if any(k in n for k in keys) and not any(x in n for x in exclude):
            return p.relative_to(BASE).as_posix()
    return None


spec = [
    (find(("home", "present")), "Presentazione", "🏠", True),
    (find(("report",), exclude=("live", "interatt")), "Report giocatore", "📄", False),
    (find(("live", "interatt")), "Report interattivi", "📊", False),
    (find(("explor", "esplor")), "Esplora giocatori", "🔎", False),
]
pages = [st.Page(path, title=t, icon=i, default=d) for path, t, i, d in spec if path]
if not pages:
    st.error("Nessuna pagina trovata.")
    st.write("File .py visti dall'app:", [p.relative_to(BASE).as_posix() for p in FILES])
    st.stop()
missing = [t for path, t, _, _ in spec if not path]
if missing:
    st.sidebar.warning("Pagine non trovate: " + ", ".join(missing))
st.navigation(pages).run()
