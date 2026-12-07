"""Web app (Streamlit): scegli un giocatore e scarica i primi due report (profile + archetype)."""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import streamlit as st

import report_service as rs

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"

st.set_page_config(page_title="Player Report", page_icon="⚽", layout="wide")
st.title("⚽ Player Report")
st.caption("Report 1 (profilo) e report 2 (archetipo) per ogni giocatore dei Top 5 campionati.")


# ---------------------------------------------------------------- dati
@st.cache_resource(show_spinner="Preparo i dati (metriche, percentili, PCA, archetipi)…")
def load_prepared(ds_bytes: bytes, touches_bytes: bytes):
    with tempfile.TemporaryDirectory() as tmp:
        d, t = Path(tmp) / "dataset_finale.csv", Path(tmp) / "touches.csv.gz"
        d.write_bytes(ds_bytes)
        t.write_bytes(touches_bytes)
        return rs.prepare(d, t)


local_ds, local_t = DATA_DIR / "dataset_finale.csv", DATA_DIR / "touches.csv.gz"
with st.sidebar:
    st.header("Dati")
    up_ds = st.file_uploader("dataset_finale.csv", type="csv")
    up_t = st.file_uploader("touches.csv.gz", type=["gz", "csv"])
    st.caption("Se non carichi nulla, usa i file nella cartella `data/` del repository (se ci sono).")

if up_ds is not None and up_t is not None:
    ds_bytes, t_bytes, src = up_ds.getvalue(), up_t.getvalue(), "file caricati"
elif local_ds.exists() and local_t.exists():
    ds_bytes, t_bytes, src = local_ds.read_bytes(), local_t.read_bytes(), "file del repository"
else:
    st.info("Carica `dataset_finale.csv` e `touches.csv.gz` nella barra laterale per iniziare.")
    st.stop()

try:
    prepared = load_prepared(ds_bytes, t_bytes)
except SystemExit as exc:      # il codice dei report usa SystemExit per i messaggi d'errore sui dati
    st.error(str(exc))
    st.stop()
except Exception as exc:       # noqa: BLE001
    st.error(f"Errore nella preparazione dei dati: {type(exc).__name__}: {exc}")
    st.stop()

opts = rs.player_options(prepared)
st.sidebar.success(f"{len(opts)} giocatori nel campione ({src})")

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
            st.session_state["result"] = (pid, rs.render_reports(prepared, pid, dpi=dpi, accent=accent))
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
