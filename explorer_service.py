"""Logica della tabella di esplorazione (senza Streamlit, testabile): filtri sui giocatori e criteri su score/metriche."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import player_report as pr
from report_service import Prepared


@dataclass
class Explorer:
    info: pd.DataFrame            # una riga per giocatore: Giocatore, Squadra, Campionato, Ruolo, Archetipo, Minuti, Eta'
    scores: dict[str, pd.DataFrame]   # {"campione": df, "ruolo": df}: 9 score (0-100), colonne = etichette
    metrics: dict[str, pd.DataFrame]  # {"campione": df, "ruolo": df}: metriche singole (0-100), colonne = etichette
    score_cols: list[str]
    metric_cols: list[str]


def _pct(df: pd.DataFrame, groups: pd.Series | None) -> pd.DataFrame:
    """Percentile 0-100 come nel radar: quota di giocatori con valore strettamente inferiore (sul campione o sul ruolo)."""
    if groups is None:
        return ((df.rank(method="min") - 1) / len(df) * 100).round(0)
    out = df.groupby(groups.values).rank(method="min") - 1
    size = df.groupby(groups.values)[df.columns[0]].transform("size").values[:, None]
    return (out / size * 100).round(0)


def metric_label_map(cols: list[str]) -> dict[str, str]:
    """Etichette leggibili delle metriche; in caso di nomi uguali (vol_ e joint_) si aggiunge una nota."""
    base = {c: pr._pretty(c) for c in cols}
    counts = pd.Series(base).value_counts()
    return {c: (n if counts[n] == 1 else f"{n} ({'volume' if c.startswith('vol_') else 'volume + %'})") for c, n in base.items()}


def build_explorer(p: Prepared) -> Explorer:
    sc = p.df_score.reset_index(drop=True)
    # df_pct / df_pct_sim possono avere un ordine diverso da df_score: si allinea sempre per playerId
    pct = p.df_pct.set_index("playerId").loc[sc["playerId"].values].reset_index()
    role = sc["role"].astype(str)

    # archetipo di ogni giocatore (stessi cluster dei report: PCA sulle metriche per 100 tocchi)
    sim_ids = p.df_pct_sim["playerId"].values
    arche_by_id: dict = {}
    for r in sorted(role.unique()):
        a = pr.compute_archetypes(p.df_pct_sim, p.comps_arch, r)
        names = np.asarray(a["names"], dtype=object)
        for pos, lab in zip(a["pos"], a["labels"]):
            arche_by_id[sim_ids[pos]] = names[lab]
    arche = sc["playerId"].map(arche_by_id).fillna("")

    info = pd.DataFrame({
        "playerId": sc["playerId"].astype("int64"),
        "Giocatore": sc["name"],
        "Squadra": [pr.team_name(t) for t in sc["teamId"]],
        "Campionato": [pr.team_league(t) or "?" for t in sc["teamId"]],
        "Ruolo": role,
        "Archetipo": arche,
        "Minuti": sc["minuti_totali"].round(0).astype(int),
        "Età": pd.to_numeric(sc["age"], errors="coerce"),
    })

    score_df = sc[pr.SCORE_COLS].astype(float).rename(columns=pr.SCORE_LABELS)
    metric_src = [c for c in pct.columns if c.startswith(("vol_", "joint_"))]
    metric_df = pct[metric_src].astype(float).rename(columns=metric_label_map(metric_src))
    scores = {"campione": _pct(score_df, None), "ruolo": _pct(score_df, role)}
    metrics = {"campione": _pct(metric_df, None), "ruolo": _pct(metric_df, role)}
    return Explorer(info, scores, metrics, list(score_df.columns), list(metric_df.columns))


def base_filter(info: pd.DataFrame, leagues=(), teams=(), roles=(), archetypes=(), min_minutes=0, age_range=None) -> pd.Series:
    """Filtri anagrafici (campionato, squadra, ruolo, archetipo 'Ruolo · Archetipo', minuti, eta'): True = resta in tabella."""
    m = pd.Series(True, index=info.index)
    if leagues:
        m &= info["Campionato"].isin(leagues)
    if teams:
        m &= info["Squadra"].isin(teams)
    if roles:
        m &= info["Ruolo"].isin(roles)
    if archetypes:
        m &= (info["Ruolo"] + " · " + info["Archetipo"]).isin(archetypes)
    m &= info["Minuti"] >= min_minutes
    if age_range is not None:
        lo, hi = age_range
        m &= info["Età"].isna() | info["Età"].between(lo, hi)
    return m


def match_criteria(values: pd.DataFrame, thresholds: dict[str, float], mode: str = "all") -> pd.Series:
    """Giocatori che rispettano i criteri (percentile >= soglia). mode: 'all' = tutti i criteri, 'any' = almeno uno."""
    if not thresholds:
        return pd.Series(False, index=values.index)
    ok = pd.concat([values[c] >= t for c, t in thresholds.items()], axis=1)
    return ok.all(axis=1) if mode == "all" else ok.any(axis=1)
