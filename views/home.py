"""Pagina di presentazione."""
import streamlit as st
import streamlit.components.v1 as components

from common import X_HANDLE, X_URL

st.markdown("# ⚽ Onesto Analisi")
st.markdown("##### Football data analytics indipendente")

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown(
        """
Onesto Analisi è un progetto **indipendente** di analisi dei dati del calcio.
Parto dai dati evento e posizionali delle partite dei **Top 5 campionati europei (stagione 2026/27)**
e costruisco da solo metriche, modelli e visualizzazioni.

**Cosa trovi in questa app**
- **Report giocatore** – profilo con score e percentili, e report sull'archetipo di appartenenza con i giocatori più simili.
- **Archetipi** – i giocatori di ogni ruolo sono raggruppati per stile di gioco (PCA + KMeans sulle metriche per 100 tocchi).
- **9 score globali** (da 0 a 100) costruiti su metriche proprie, tra cui xG, xA e Pass/Carry Expected Threat.
- **Esplora giocatori** – una tabella filtrabile per campionato, squadra, ruolo e archetipo che evidenzia i giocatori sopra le soglie scelte su score e metriche.
"""
    )
    st.markdown("**Formazione**")
    st.markdown("Attestato in **Football Data Analysis** con **SICS** e **Soccerment**.")
    st.markdown("&nbsp;")
    a, b = st.columns(2)
    with a:
        st.page_link("views/report.py", label="Genera un report", icon="📄", use_container_width=True)
    with b:
        st.page_link("views/explorer.py", label="Esplora i giocatori", icon="🔎", use_container_width=True)
    st.link_button(f"Seguimi su X · {X_HANDLE}", X_URL)

with right:
    st.markdown(f"**Su X: [{X_HANDLE}]({X_URL})**")
    components.html(
        f"""
<a class="twitter-timeline" data-height="560" data-chrome="noheader nofooter" href="{X_URL}?ref_src=twsrc%5Etfw">
  Post di {X_HANDLE}</a>
<script async src="https://platform.twitter.com/widgets.js" charset="utf-8"></script>
""",
        height=580,
        scrolling=True,
    )
    st.caption("Se la timeline non si carica (blocco del browser), apri direttamente il profilo con il pulsante a sinistra.")
