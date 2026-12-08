"""Generatore dei report 1 (profilo) e 2 (archetipo)."""
import io
import zipfile

import streamlit as st

import player_report as pr
import report_service as rs
from common import load_all

st.title("📄 Report giocatore")
st.caption("Report 1 (profilo) e report 2 (archetipo) per ogni giocatore dei Top 5 campionati.")

prepared, _, update_label = load_all()
opts = rs.player_options(prepared).copy()
opts["league"] = [pr.team_league(t) or "?" for t in opts["teamId"]]
st.caption(f"{len(opts)} giocatori nel campione")

# ---- filtri a cascata: campionato -> squadra -> ruolo -> giocatore
c1, c2, c3 = st.columns(3)
league = c1.selectbox("Campionato", ["Tutti"] + sorted(opts["league"].unique()))
v = opts if league == "Tutti" else opts[opts["league"] == league]
team = c2.selectbox("Squadra", ["Tutte"] + sorted(v["team"].astype(str).unique()))
v = v if team == "Tutte" else v[v["team"].astype(str) == team]
role = c3.selectbox("Ruolo", ["Tutti"] + sorted(v["role"].unique()))
view = v if role == "Tutti" else v[v["role"] == role]
st.caption(f"{len(view)} giocatori con i filtri scelti")
label = st.selectbox("Giocatore (scrivi per cercare)", view["label"].tolist(), index=None, placeholder="Nome, squadra o ruolo…")

with st.expander("Opzioni"):
    o1, o2 = st.columns(2)
    dpi = o1.slider("Risoluzione (dpi)", 100, 600, 200, 50, help="Più alta = immagine più grande e più lenta")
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
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in images.items():
            z.writestr(n, b)
    st.download_button("⬇️ Scarica entrambi (zip)", buf.getvalue(), file_name=f"reports_{pid}.zip", mime="application/zip")
    tabs = st.tabs(["Report 1 · Profilo", "Report 2 · Archetipo"])
    for tab, n in zip(tabs, images):
        with tab:
            st.image(images[n], use_container_width=True)
            st.download_button("⬇️ Scarica PNG", images[n], file_name=n, mime="image/png", key=n)
