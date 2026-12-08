"""Tabella di esplorazione: filtri anagrafici + criteri su score/metriche, con evidenziazione."""
import pandas as pd
import streamlit as st

import explorer_service as ex
from common import load_all

st.title("🔎 Esplora giocatori")
st.caption("Filtra il campione, scegli le soglie su score o metriche: i giocatori che le rispettano vengono evidenziati.")

_, E, _ = load_all()
info = E.info

with st.sidebar:
    st.header("Filtri")
    leagues = st.multiselect("Campionato", sorted(info["Campionato"].unique()))
    pool = info if not leagues else info[info["Campionato"].isin(leagues)]
    teams = st.multiselect("Squadra", sorted(pool["Squadra"].unique()))
    roles = st.multiselect("Ruolo", sorted(info["Ruolo"].unique()))
    ap = info if not roles else info[info["Ruolo"].isin(roles)]
    arch_all = sorted((ap["Ruolo"] + " · " + ap["Archetipo"]).unique())
    archs = st.multiselect("Archetipo", arch_all)
    min_min = st.slider("Minuti minimi", 0, int(info["Minuti"].max()), 600, 50)
    ages = info["Età"].dropna()
    age_rng = st.slider("Età", int(ages.min()), int(ages.max()), (int(ages.min()), int(ages.max()))) if len(ages) else None
    if age_rng and age_rng == (int(ages.min()), int(ages.max())):
        age_rng = None

st.subheader("Criteri di evidenziazione")
s1, s2, s3 = st.columns([2, 1, 1])
scope_lbl = s1.radio("Percentile calcolato rispetto a", ["Tutto il campione", "Giocatori dello stesso ruolo"], horizontal=True)
scope = "campione" if scope_lbl == "Tutto il campione" else "ruolo"
mode_lbl = s2.radio("Combinazione", ["Tutti (AND)", "Almeno uno (OR)"], horizontal=True)
mode = "all" if mode_lbl.startswith("Tutti") else "any"
only = s3.toggle("Mostra solo evidenziati", value=False)

k1, k2 = st.columns(2)
sel_scores = k1.multiselect("Score globali", E.score_cols)
sel_metrics = k2.multiselect("Metriche singole", E.metric_cols)
thr_scores, thr_metrics = {}, {}
if sel_scores or sel_metrics:
    cols = st.columns(3)
    for i, c in enumerate(sel_scores):
        thr_scores[c] = cols[i % 3].slider(f"{c} ≥", 0, 100, 70, 5, key=f"s_{c}")
    for j, c in enumerate(sel_metrics):
        thr_metrics[c] = cols[(len(sel_scores) + j) % 3].slider(f"{c} ≥", 0, 100, 70, 5, key=f"m_{c}")

mask = ex.base_filter(info, leagues, teams, roles, archs, min_min, age_rng)
hit = pd.Series(False, index=info.index)
if thr_scores or thr_metrics:
    parts = []
    if thr_scores:
        parts.append(ex.match_criteria(E.scores[scope], thr_scores, mode))
    if thr_metrics:
        parts.append(ex.match_criteria(E.metrics[scope], thr_metrics, mode))
    hit = pd.concat(parts, axis=1).all(axis=1) if mode == "all" else pd.concat(parts, axis=1).any(axis=1)

crit_cols = list(thr_scores) + list(thr_metrics)
table = info.drop(columns="playerId").copy()
for c in thr_scores:
    table[c] = E.scores[scope][c]
for c in thr_metrics:
    table[c] = E.metrics[scope][c]
table.insert(0, "✔", hit.map({True: "✔", False: ""}))
table = table[mask]
if only and (thr_scores or thr_metrics):
    table = table[table["✔"] == "✔"]
table = table.sort_values(["✔", "Minuti"], ascending=[False, False]).reset_index(drop=True)

n_hit = int((hit & mask).sum())
st.markdown(f"**{len(table)}** giocatori in tabella" + (f" · **{n_hit}** evidenziati" if (thr_scores or thr_metrics) else ""))


def _hl(row):
    return ["background-color: rgba(255,179,0,0.28)" if row["✔"] == "✔" else "" for _ in row]


styled = table.style.apply(_hl, axis=1) if (thr_scores or thr_metrics) else table.style
cfg = {c: st.column_config.ProgressColumn(c, min_value=0, max_value=100, format="%d") for c in crit_cols}
cfg["✔"] = st.column_config.TextColumn("✔", width="small")
st.dataframe(styled, use_container_width=True, hide_index=True, column_config=cfg, height=620)
st.download_button("⬇️ Scarica CSV", table.to_csv(index=False).encode("utf-8"), file_name="giocatori_filtrati.csv", mime="text/csv")
