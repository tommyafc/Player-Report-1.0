"""Parti condivise dalle pagine: ricerca dati, caricamento in cache, stile."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

import explorer_service as ex
import report_service as rs

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
X_URL = "https://x.com/Onesto_analyst"
X_HANDLE = "@Onesto_analyst"


def find_data(name: str) -> Path | None:
    """Cerca il file in data/, nella cartella dell'app, nella cartella di lavoro e (ultima risorsa) ovunque nel repository."""
    for base in (DATA_DIR, HERE, Path.cwd(), Path.cwd() / "data"):
        if (base / name).is_file():
            return base / name
    for base in (HERE, Path.cwd()):
        hit = next((f for f in base.rglob(name) if f.is_file()), None)
        if hit:
            return hit
    return None


@st.cache_resource(show_spinner="Preparo i dati (metriche, percentili, PCA, archetipi)…")
def _load_prepared(dataset: str, touches: str, _mtimes: tuple, by_role: bool = False):
    return rs.prepare(Path(dataset), Path(touches), by_role=by_role)


@st.cache_resource(show_spinner="Preparo la tabella dei giocatori…")
def _load_explorer(dataset: str, touches: str, _mtimes: tuple):
    return ex.build_explorer(_load_prepared(dataset, touches, _mtimes))


def load_all(by_role: bool = False):
    """by_role=True: score e metriche confrontati solo con i pari ruolo. Ritorna (Prepared, Explorer, update_label); mostra un errore e ferma la pagina se i dati mancano."""
    dataset, touches = find_data("dataset_finale.csv"), find_data("touches.csv.gz")
    if dataset is None or touches is None:
        missing = [n for n, f in (("dataset_finale.csv", dataset), ("touches.csv.gz", touches)) if f is None]
        st.error(f"Dati non trovati: manca {', '.join(f'`{m}`' for m in missing)}. Mettili nella cartella `data/` del repository.")
        with st.expander("Dettagli per capire cosa manca"):
            st.write("Cartella dell'app:", str(HERE))
            st.write("File presenti nella cartella dell'app:", sorted(p.name for p in HERE.iterdir()))
            st.write("File presenti in `data/`:", sorted(p.name for p in DATA_DIR.iterdir()) if DATA_DIR.exists() else "la cartella `data/` non esiste")
        st.stop()
    pr_file = HERE / "player_report.py"   # cambia il codice dei report -> la cache dei dati si invalida da sola
    key = (dataset.stat().st_mtime, touches.stat().st_mtime, pr_file.stat().st_mtime if pr_file.exists() else 0)
    try:
        prepared = _load_prepared(str(dataset), str(touches), key, by_role)
        explorer = _load_explorer(str(dataset), str(touches), key)
    except SystemExit as exc:      # il codice dei report usa SystemExit per i messaggi d'errore sui dati
        st.error(str(exc))
        st.stop()
    except Exception as exc:       # noqa: BLE001
        st.error(f"Errore nella preparazione dei dati: {type(exc).__name__}: {exc}")
        st.stop()
    upd = find_data("update_label.txt")
    return prepared, explorer, (upd.read_text().strip() if upd else None)
