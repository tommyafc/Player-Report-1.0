"""Dati dei report interattivi (blocchi e archetipo): niente grafica, solo strutture pronte da disegnare in Streamlit/Plotly.
Stessi calcoli di player_report.make_report_scores e make_report_archetype."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

import player_report as pr


def player_header(p, player_id: int) -> dict:
    """Anagrafica per la testata della pagina + colore principale (dal logo, se scaricabile)."""
    ctx = pr._build_ctx(player_id, p.df_score, p.df_pct, p.df_pct_sim, p.comps, p.touches, len(p.df_pct), "", p.min_minutes, None)
    h = dict(ctx.player)
    h.update(role=ctx.role, accent=ctx.accent, accent_soft=ctx.accent_soft, on_accent=ctx.on_accent, logo=ctx.logo)
    return h


# ------------------------------------------------------------------
# BLOCCHI (report 3)
# ------------------------------------------------------------------
def score_blocks(p, player_id: int) -> dict:
    """{'bar_lo','bar_hi','blocks':[{key,title,score,rows:[{level,label,t,raw,inv}]}]} con le stesse righe del report 3."""
    ctx = pr._build_ctx(player_id, p.df_score, p.df_pct, p.df_pct_sim, p.comps, p.touches, len(p.df_pct), "", p.min_minutes, None)
    allt = p.df_score[[c for c in p.df_score.columns if isinstance(c, str) and c.startswith("cmp|")]].to_numpy(dtype=float)
    bar_hi = float(np.ceil(np.nanpercentile(allt, 99.5)))
    bar_hi = min(max(bar_hi, 60.0), pr.T_MAX)
    blocks = []
    for sc in pr.SCORE_COLS:
        rows = []
        for lv, lab, t, tmin, tmax, rv, kind in pr._score_items(ctx, sc):
            raw = None
            if rv is not None:
                raw = f"{rv:.1f}%" if kind == "%" else (f"{rv:.2f}*" if kind == "p" else f"{rv:.2f}")
            rows.append(dict(level=lv, label=lab, t=float(t), raw=raw, inv=(sc, lab) in pr.INVERTED))
        blocks.append(dict(key=sc, title=pr.SCORE_LABELS[sc], score=float(ctx.row_score[sc]), rows=rows))
    return dict(bar_lo=100.0 - bar_hi, bar_hi=bar_hi, blocks=blocks)


# ------------------------------------------------------------------
# ARCHETIPO (report 2)
# ------------------------------------------------------------------
def archetype_data(p, player_id: int, n_similar: int = 3) -> dict:
    ctx = pr._build_ctx(player_id, p.df_score, p.df_pct, p.df_pct_sim, p.comps, p.touches, len(p.df_pct), "", p.min_minutes, None)
    arch = pr.compute_archetypes(p.df_arch, p.comps_arch, ctx.role)
    pid_arr = p.df_arch["playerId"].values[arch["pos"]]
    me = int(np.where(pid_arr == player_id)[0][0])
    my_cluster = int(arch["labels"][me])
    probs = pr.archetype_membership(arch, arch["X"][me])

    sc = p.df_score.set_index("playerId")
    pts = pd.DataFrame({
        "playerId": pid_arr,
        "name": p.df_arch["name"].values[arch["pos"]],
        "team": [pr.team_name(t) for t in sc.loc[pid_arr, "teamId"]],
        "x": arch["X"][:, 0], "y": arch["X"][:, 1],
        "cluster": arch["labels"].astype(int),
    })
    pts["archetype"] = [arch["names"][c] for c in pts["cluster"]]
    pts["is_me"] = pts["playerId"] == player_id
    pts["in_mine"] = pts["cluster"] == my_cluster

    hull = None
    mine = pts[pts["in_mine"]][["x", "y"]].to_numpy()
    if len(mine) >= 3:
        try:
            from scipy.spatial import ConvexHull
            hull = mine[ConvexHull(mine).vertices]
        except Exception:  # noqa: BLE001
            hull = None
    me_xy = pts.loc[me, ["x", "y"]].to_numpy(dtype=float)
    cand = pts[pts["in_mine"] & ~pts["is_me"]]
    d_me = np.hypot(cand["x"] - me_xy[0], cand["y"] - me_xy[1])
    near = set(d_me.sort_values().index[:30])
    pts["labelled"] = pts.index.isin(near) | pts["is_me"]

    order = np.argsort(probs)[::-1][:4]
    membership = [dict(name=arch["names"][c], pct=float(probs[c]), mine=bool(c == my_cluster)) for c in order]

    # giocatori piu' simili (PCA per 100 tocchi), con i 9 score per i radar
    sim = pr.find_similar_players(p.df_pct_sim, p.comps, player_id, top_n=n_similar, only_shared_roles=True)
    similar = []
    if sim is not None and not sim.empty:
        for _, r in sim.iterrows():
            row = p.df_score.loc[p.df_score["playerId"] == int(r["playerId"])]
            if row.empty:
                continue
            similar.append(dict(playerId=int(r["playerId"]), name=r["name"], team=pr.team_name(r["teamId"]), teamId=r["teamId"],
                                similarity=float(r["similarity_score"]),
                                scores=[float(row.iloc[0][c]) for c in pr.SCORE_COLS]))
    return dict(
        role=ctx.role, my_cluster=my_cluster, my_name=arch["names"][my_cluster], desc=arch["descs"][my_cluster],
        n_in=int((arch["labels"] == my_cluster).sum()), n_role=len(arch["labels"]), evr=float(np.sum(p.evr_arch)),
        points=pts, hull=hull, centroids=[(arch["names"][c], float(arch["centroids"][c][0]), float(arch["centroids"][c][1]))
                                          for c in range(arch["k"])],
        membership=membership, similar=similar,
        scores=[float(ctx.row_score[c]) for c in pr.SCORE_COLS],
        score_labels=[pr.SCORE_LABELS[c] for c in pr.SCORE_COLS],
        highs=[float(np.ceil(p.df_score[c].astype(float).max())) for c in pr.SCORE_COLS],
    )


# ------------------------------------------------------------------
# SCATTER: tutti i giocatori, score globali / intermedi / singoli
# ------------------------------------------------------------------
LEVELS = ("Global scores", "Intermediate metrics", "Single metrics")


def scatter_data(p):
    """(tabella giocatori, {livello: {etichetta: colonna}}). Le colonne sono i T-score di df_score nella modalita' scelta."""
    df = p.df_score
    opts = {lv: {} for lv in LEVELS}
    for sc in pr.SCORE_COLS:
        opts[LEVELS[0]][pr.SCORE_LABELS[sc]] = sc
        parent = None
        items = []
        for c in df.columns:
            if isinstance(c, str) and c.startswith(f"cmp|{sc}|"):
                _, _, idx, lv, lab = c.split("|", 4)
                items.append((int(idx), lv, lab, c))
        for _, lv, lab, c in sorted(items):
            if lv == "a":
                parent = lab
                opts[LEVELS[1]][f"{pr.SCORE_LABELS[sc]} › {lab}"] = c
            else:
                opts[LEVELS[2]][f"{pr.SCORE_LABELS[sc]} › {parent} › {lab}" if parent else f"{pr.SCORE_LABELS[sc]} › {lab}"] = c
    cols = ["playerId", "name", "teamId", "role", "minuti_totali"]
    t = df[cols].copy()
    t["team"] = [pr.team_name(x) for x in t["teamId"]]
    t["league"] = [pr.team_league(x) or "?" for x in t["teamId"]]
    return t.reset_index(drop=True), opts, df
