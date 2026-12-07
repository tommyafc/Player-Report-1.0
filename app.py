"""Web app (Streamlit): scegli un giocatore e scarica i primi due report (profile + archetype)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import streamlit as st

import report_service as rs

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"

st.set_page_config(page_title="Player Report", page_icon="⚽", layout="wide")
st.title("⚽ Player Report")
st.caption("Report 1 (profilo) e report 2 (archetipo) per ogni giocatore dei Top 5 campionati.")


# ---------------------------------------------------------------- dati (gia' dentro l'app: cartella data/)
DATASET, TOUCHES = DATA_DIR / "dataset_finale.csv", DATA_DIR / "touches.csv.gz"
UPDATE_FILE = DATA_DIR / "update_label.txt"   # es. "07.12.2026": data mostrata nel footer dei report


@st.cache_resource(show_spinner="Preparo i dati (metriche, percentili, PCA, archetipi)…")
def load_prepared(_mtimes: tuple):
    return rs.prepare(DATASET, TOUCHES)


if not (DATASET.exists() and TOUCHES.exists()):
    st.error("Dati non trovati: servono `data/dataset_finale.csv` e `data/touches.csv.gz` nel repository.")
    st.stop()

try:
    prepared = load_prepared((DATASET.stat().st_mtime, TOUCHES.stat().st_mtime))
except SystemExit as exc:      # il codice dei report usa SystemExit per i messaggi d'errore sui dati
    st.error(str(exc))
    st.stop()
except Exception as exc:       # noqa: BLE001
    st.error(f"Errore nella preparazione dei dati: {type(exc).__name__}: {exc}")
    st.stop()
update_label = UPDATE_FILE.read_text().strip() if UPDATE_FILE.exists() else None

opts = rs.player_options(prepared)
st.caption(f"{len(opts)} giocatori nel campione")

# ---------------------------------------------------------------- selezione
c1, c2 = st.columns([1, 3])
with c1:
    role = st.selectbox("Ruolo", ["Tutti"] + sorted(opts["role"].unique()))
view = opts if role == "Tutti" else opts[opts["role"] == role]
with c2:
    label = st.selectbox("Giocatore (scrivi per cercare)", view["label"].tolist(), index=None,
                         placeholder="Nome, squadra o ruolo…")

with st.expander("Opzioni"):
    o1, o2 = st.columns(2)
    dpi = o1.slider("Risoluzione (dpi)", 100, 600, 200, 50, help="Piu' alta = immagine piu' grande e piu' lenta")
    use_accent = o2.checkbox("Colore principale manuale (default: dal logo della squadra)")
    accent = o2.color_picker("Colore", "#e21a2c") if use_accent else None

if label is None:
    st.stop()
row = view[view["label"] == label].iloc[0]
pid = int(row["playerId"])

if st.button("Genera i report", type="primary"):
    with st.spinner(f"Genero i report di {row['name']}…"):
        try:
            st.session_state["result"] = (pid, rs.render_reports(prepared, pid, dpi=dpi, accent=accent, update_label=update_label))
        except SystemExit as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Errore nella generazione: {type(exc).__name__}: {exc}")

res = st.session_state.get("result")
if res and res[0] == pid:
    images = res[1]
    names = list(images)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in images.items():
            z.writestr(n, b)
    st.download_button("⬇️ Scarica entrambi (zip)", buf.getvalue(), file_name=f"reports_{pid}.zip", mime="application/zip")
    tabs = st.tabs(["Report 1 · Profilo", "Report 2 · Archetipo"])
    for tab, n in zip(tabs, names):
        with tab:
            st.image(images[n], use_container_width=True)
            st.download_button("⬇️ Scarica PNG", images[n], file_name=n, mime="image/png", key=n)
