#!/usr/bin/env python3
"""
player_report.py
================
Genera l'immagine "player report" (radar profilo, heatmap tocchi, top metriche
in/fuori possesso, strength zone, giocatori piu' simili) a partire dal dataset
creato da build_dataset.py.

Prerequisiti:  dataset_finale.csv  e  touches.csv.gz  (output di build_dataset.py)

Uso
---
  python player_report.py "Khvicha Kvaratskhelia"
  python player_report.py "Nico Gonzalez" "Nico González"     # piu' giocatori
  python player_report.py --id 345322                         # per playerId
  python player_report.py "Kvaratskhelia" --type takeon       # report 3: take-on delle ali (serve sequence_events.csv.gz)
  python player_report.py "Kvaratskhelia" --type carry        # report 4: carry delle ali
  python player_report.py "Rodri" --dpi 600 --out-dir report/

Come ragiona il report
----------------------
* Metriche generali (profilo, top metriche, strength zone): normalizzate per 90 minuti.
* Similarita' (PCA / giocatori simili): normalizzata per 100 tocchi.
* Entrano nel confronto solo i non-portieri con minuti > (media - 1 dev.std.) dei minuti.
* Ogni metrica diventa un percentile (rank) sul campione; i 9 "score" del profilo sono
  medie di percentili ri-percentualizzate (0-100).
* "Peers" = giocatori con lo stesso ruolo (Centre Back, Full Back, Midfielder, ...).
* I giocatori simili si cercano con una PCA a 12 componenti sulle metriche percentili.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import io
import sys
import urllib.request
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

# ============================================================
# CONFIGURAZIONE
# ============================================================
DATASET = Path("dataset_finale.csv")
TOUCHES = Path("touches.csv.gz")
SEQ_EVENTS = Path("sequence_events.csv.gz")
OUT_DIR = Path(".")
DPI = 1400

SEASON = "2026/27"
HANDLE = "@onesto_analyst"
UPDATE_LABEL = None  # es. "20.11.2026"; se None si usa la data di modifica del dataset

MINUTES_UNIT = 90  # metriche generali: per 90 minuti
TOUCH_UNIT = 100   # similarita' (PCA): per 100 tocchi
PCA_COMPONENTS = 12
PCA_SEED = 14

# ============================================================
# SQUADRE  (teamId WhoScored -> nome), raggruppate per campionato
# ============================================================
LEAGUES = {
    "Serie A": {
        80: "AC Milan", 300: "Atalanta", 71: "Bologna", 78: "Cagliari", 1290: "Como", 85: "Venezia",
        73: "Fiorentina", 278: "Genoa", 75: "Inter", 87: "Juventus", 77: "Lazio", 79: "Lecce",
        276: "Napoli", 24341: "Parma", 2732: "Frosinone", 84: "Roma", 2889: "Sassuolo", 72: "Torino",
        86: "Udinese", 269: "Monza",
    },
    "Premier League": {
        13: "Arsenal", 167: "Manchester City", 15: "Chelsea", 32: "Manchester United", 26: "Liverpool",
        30: "Tottenham Hotspur", 23: "Newcastle United", 24: "Aston Villa", 31: "Everton", 165: "Ipswich",
        162: "Crystal Palace", 211: "Brighton & Hove Albion", 170: "Fulham", 189: "Brentford",
        183: "Bournemouth", 214: "Hull", 174: "Nottingham Forest", 19: "Leeds United", 17: "Coventry",
        16: "Sunderland",
    },
    "Bundesliga": {
        37: "Bayern Munich", 44: "Borussia Dortmund", 7614: "RB Leipzig", 41: "VfB Stuttgart",
        1211: "Hoffenheim", 36: "Bayer Leverkusen", 50: "Freiburg", 45: "Eintracht Frankfurt",
        1730: "Augsburg", 219: "Mainz 05", 796: "Union Berlin", 134: "Borussia M.Gladbach",
        38: "Hamburger SV", 282: "FC Koln", 42: "Werder Bremen", 39: "Schalke 04", 810: "Paderborn",
        1134: "Elversberg",
    },
    "Ligue 1": {
        614: "Angers", 308: "Auxerre", 2332: "Brest", 217: "Le Havre", 611: "Le Mans", 309: "Lens",
        607: "Lille", 146: "Lorient", 228: "Lyon", 249: "Marseille", 248: "Monaco", 613: "Nice",
        2832: "Paris FC", 304: "Paris Saint-Germain", 313: "Rennes", 148: "Strasbourg", 246: "Toulouse",
        229: "Troyes",
    },
    "La Liga": {
        65: "Barcelona", 52: "Real Madrid", 63: "Atletico Madrid", 54: "Real Betis", 68: "Real Sociedad",
        67: "Sevilla", 53: "Athletic Club", 839: "Villarreal", 59: "Deportivo de A Coruna",
        56: "Racing Santander", 62: "Celta Vigo", 60: "Deportivo Alaves", 70: "Espanyol",
        64: "Rayo Vallecano", 819: "Getafe", 131: "Osasuna", 832: "Levante", 833: "Elche",
        55: "Valencia", 69: "Malaga",
    },
}
TEAM_NAMES = {tid: name for league in LEAGUES.values() for tid, name in league.items()}
TEAM_LEAGUE = {tid: lg for lg, teams in LEAGUES.items() for tid in teams}


def team_name(team_id) -> str:
    try:
        return TEAM_NAMES.get(int(float(team_id)), str(team_id))
    except (TypeError, ValueError):
        return str(team_id)


def team_league(team_id) -> str:
    try:
        return TEAM_LEAGUE.get(int(float(team_id)), "")
    except (TypeError, ValueError):
        return ""


def get_role_label(position_str) -> str:
    if isinstance(position_str, list):
        if not position_str:
            return "Unknown"
        position_str = str(position_str[0])
    first = str(position_str).split(",")[0].strip().upper()
    if first == "DC":
        return "Centre Back"
    if first in ("DL", "DR"):
        return "Full Back"
    if first in ("DML", "DMR"):
        return "Wing Back"
    if first in ("DMC", "MC"):
        return "Midfielder"
    if first == "AMC":
        return "Attacking Midfielder"
    if first in ("FWR", "FWL", "AMR", "AML", "ML", "MR"):
        return "Winger"
    if first == "FW":
        return "Striker"
    return first


# ============================================================
# 1) DATASET -> SCORE E PERCENTILI
# ============================================================
# Colonne grezze del dataset che vengono normalizzate per 100 tocchi
SHOT_ZONES = ("ib", "ob", "hd", "ft")  # dentro area, fuori area, di testa, di piede
CHANCE_SOURCES = ("sp", "to", "ca")  # chance create da palla inattiva / dopo take-on / dopo carry
SHOT_SOURCES = ("to", "ca")  # tiri dopo un take-on / dopo un carry
SHOT_ZONE_LABELS = {"ib": "Inside_Box", "ob": "Outside_Box", "hd": "Header", "ft": "Foot"}
RATE_COLS = [
    "Interception_Attacking", "Interception_Difence", "BallRecovery_Attacking", "BallRecovery_Difence",
    "Tackle_Attacking", "Tackle_Difence", "Clearance_Head", "Clearance_Foot", "SavedShot", "cross_blocked",
    "foul", "foulfat", "smotakl", "chlwch", "tons", "tonss",
    "duelli_totali_a_terra", "duelli_totali_a_terra_vinti", "duelli_aerei_totali", "duelli_aerei_vinti",
    "Passaggi corti riusciti", "Passaggi corti sbagliati", "Passaggi medi riusciti", "Passaggi medi sbagliati",
    "Passaggi lunghi riusciti", "Passaggi lunghi sbagliati",
    "crossfatti", "crosssbagliati", "throughball_successful", "throughball_unsuccessful",
    "keypass", "assist", "prog_totali", "prog_riusciti_total", "Progressive Carries", "Carries in Box",
    "passaggi_in_area_riusciti", "passaggi_in_area_sbagliati",
    "passaggi_prog_ric", "passaggi_box_ric", "passaggi_ric",
    "shots", "shots_in", "goals",
    *[f"{c}_{z}" for z in SHOT_ZONES for c in ("shots", "shots_in", "goals")],
    "harlw_def", "harlost_def", "harlw_att", "harlost_att", "gdw_def", "gdl_def", "gdw_att", "gdl_att", "xT_pass", "xT_carry", "pass_blocked",
    "poss_lost_def", "poss_lost_att", "cross_keypass", "cross_assist",
    "pass_fwd_ok", "pass_fwd_bad", "pass_bwd_ok", "pass_bwd_bad", "error", "error_shot", "tackle_lost", "xG", "xA", "assist_all",
    *[f"chance_{z}{s}" for z in CHANCE_SOURCES for s in ("", "_ast")],
    *[f"{c}_{z}" for z in SHOT_SOURCES for c in ("shots", "shots_in", "goals")],
]

ON_BALL = [
    "joint_Short_Pass", "joint_Medium_Pass", "joint_Long_Pass", "joint_Cross", "joint_Through_Ball",
    "joint_Keypass", "joint_Progressive_Pass", "joint_Passes_into_Box",
    "joint_Forward_Pass", "joint_Backward_Pass",
    "joint_Shots_After_Take-On", "joint_Shots_After_Carry", "joint_Expected_Goals", "joint_Expected_Assists",
    "joint_Chance_Created_From_Set_Piece", "joint_Chance_Created_After_Take-On", "joint_Chance_Created_After_Carry",
    "joint_Take-On", "vol_Progressive_carry",
    "vol_Carries_into_Box", "vol_Progressive_Pass_Received", "vol_Pass_into_Box_Received",
    "vol_Pass_Received", "vol_Pass_Expected_Threat", "vol_Carry_Expected_Threat",
    "vol_Ball_Security_Dif._Half", "vol_Ball_Security_Att._Half",
    *[f"joint_Shooting_{SHOT_ZONE_LABELS[z]}" for z in SHOT_ZONES],
]
OUT_OF_BALL = [
    "joint_Aerial_Duel_Dif._Half", "joint_Aerial_Duel_Att._Half", "joint_Ground_Duel_Dif._Half",
    "joint_Ground_Duel_Att._Half", "joint_1vs1_Defending", "joint_Tackling", "vol_Clearances_Head", "vol_Clearances_Foot", "vol_Shots_Blocked",
    "vol_Interception_Dif._Half", "vol_Ball_Recovery__Dif._Half", "vol_Tackle_Won_Dif._Half",
    "vol_Interception_Att._Half", "vol_Ball_Recovery_Att._Half", "vol_Tackle_Won_Att._Half",
    "vol_foul_balance", "vol_Cross_Blocked", "vol_Pass_Blocked", "joint_Errors_Leading_to_Shot",
]
SCORE_COLS = [
    "score_box_defending", "score_deep_ballwinning", "score_high_turnovers", "score_duelling",
    "score_passing", "score_progression", "score_creation", "score_penetration", "score_shooting",
]
SCORE_LABELS = {
    "score_box_defending": "Positional Defending",
    "score_deep_ballwinning": "Deep Ball-Winning",
    "score_high_turnovers": "High Ball-Winning",
    "score_duelling": "Duelling",
    "score_passing": "Passing",
    "score_progression": "Progression",
    "score_creation": "Creation",
    "score_penetration": "Penetration",
    "score_shooting": "Shooting",
}


def load_dataset(path: Path) -> pd.DataFrame:
    ds = pd.read_csv(path)
    ds["playerId"] = ds["playerId"].astype("int64")
    missing = [c for c in RATE_COLS if c not in ds.columns]
    if missing:
        raise SystemExit(f"Il dataset non ha le colonne {missing}: rigenera dataset_finale.csv con l'ultimo build_dataset.py")
    return ds


def select_sample(ds: pd.DataFrame) -> pd.DataFrame:
    """
    Come df_90 del notebook: esclude i portieri e calcola la soglia minuti (media - dev.std.) su tutti i
    non-portieri; tiene chi supera la soglia. (touches > 0 serve solo a evitare divisioni per zero.)
    """
    s = ds[ds["position"] != "GK"].copy()
    s = s[s["minuti_totali"] > _minutes_threshold(s)]
    return s[s["touches"] > 0].copy()


def _minutes_threshold(s: pd.DataFrame) -> float:
    return s["minuti_totali"].mean() - s["minuti_totali"].std()


def min_minutes_required(ds: pd.DataFrame) -> int:
    """Minuti minimi (interi) per entrare nel campione."""
    return int(np.floor(_minutes_threshold(ds[ds["position"] != "GK"]))) + 1


def build_features(ds: pd.DataFrame, per: str = "minutes"):
    """
    Restituisce (df_score, df_pct):
      df_score -> 9 score 0-100 per giocatore (per il radar)
      df_pct   -> percentili 'vol_*' e 'joint_*' (per top metriche, strength zone, PCA)

    per = "minutes" -> conteggi per 90 minuti   (metriche generali del report)
    per = "touches" -> conteggi per 100 tocchi  (similarita' / PCA)
    Il campione (e l'ordine delle righe di df_pct) e' identico nei due casi.
    """
    s = select_sample(ds).reset_index(drop=True)
    if per == "minutes":
        denom = s["minuti_totali"] / MINUTES_UNIT
    elif per == "touches":
        denom = s["touches"] / TOUCH_UNIT
    else:
        raise ValueError("per deve essere 'minutes' o 'touches'")
    r = s[RATE_COLS].div(denom, axis=0).fillna(0)

    rk = lambda x: x.rank(pct=True)  # noqa: E731
    p: dict[str, pd.Series] = {}

    p["clearances_head"] = rk(r["Clearance_Head"])
    p["clearances_foot"] = rk(r["Clearance_Foot"])
    p["shots_blocked"] = rk(r["SavedShot"])
    p["pass_blocked"] = rk(r["pass_blocked"])  # passaggi bloccati (non intercetti), vedi build_dataset.py
    p["cross_blocked"] = rk(r["cross_blocked"])
    p["foul_balance"] = rk(r["foul"] - r["foulfat"])
    p["smotakl"] = rk(r["smotakl"])
    p["smotakl_pct"] = rk(r["smotakl"] / (r["smotakl"] + r["chlwch"]))
    p["takeons"] = rk(r["tonss"] + r["tons"])
    p["takeons_pct"] = rk(r["tons"] / (r["tonss"] + r["tons"]))
    for k in ("Interception_Difence", "BallRecovery_Difence", "Tackle_Difence",
              "BallRecovery_Attacking", "Interception_Attacking", "Tackle_Attacking"):
        p[k] = rk(r[k])

    for label, key in (("short", "corti"), ("medium", "medi"), ("long", "lunghi")):
        ok, ko = r[f"Passaggi {key} riusciti"], r[f"Passaggi {key} sbagliati"]
        p[f"{label}_vol"] = rk(ok + ko)
        p[f"{label}_pct"] = rk(ok / (ok + ko))
    p["cross_vol"] = rk(r["crossfatti"] + r["crosssbagliati"])
    p["cross_pct"] = rk(r["crossfatti"] / (r["crossfatti"] + r["crosssbagliati"]))
    # passaggi in avanti / indietro: volume + precisione
    for k in ("fwd", "bwd"):
        tot = r[f"pass_{k}_ok"] + r[f"pass_{k}_bad"]
        p[f"{k}_vol"] = rk(tot)
        p[f"{k}_pct"] = rk(r[f"pass_{k}_ok"] / tot)
    # errori (volume + % che portano a un tiro avversario): usati con segno negativo in box defending
    p["err_vol"] = rk(r["error"])
    p["err_shot_pct"] = rk(r["error_shot"] / r["error"])
    # tackling: volume dei tackle tentati (vinti + persi) + % di tackle vinti (i persi pesano via la %)
    tk_won = r["Tackle_Difence"] + r["Tackle_Attacking"]
    tk_tot = tk_won + r["tackle_lost"]
    p["tackling_vol"] = rk(tk_tot)
    p["tackling_pct"] = rk(tk_won / tk_tot)
    # Expected Goals: xG grezzo (volume) + differenza gol - xG (finalizzazione sopra/sotto l'atteso)
    p["xg_vol"] = rk(r["xG"])
    p["xg_diff"] = rk(r["goals"] - r["xG"])
    # Expected Assists: xA grezzo (volume) + differenza assist - xA (assist totali, rispetto all'atteso)
    p["xa_vol"] = rk(r["xA"])
    p["xa_diff"] = rk(r["assist_all"] - r["xA"])
    # chance create (key pass) per origine: volume + % che diventano assist
    for z in CHANCE_SOURCES:
        p[f"chance_{z}_vol"] = rk(r[f"chance_{z}"])
        p[f"chance_{z}_pct"] = rk(r[f"chance_{z}_ast"] / r[f"chance_{z}"])
    # tiri dopo take-on / dopo carry: stessa doppia componente dei tiri per zona
    for z in SHOT_SOURCES:
        p[f"shots_vol_{z}"] = rk(r[f"shots_{z}"])
        p[f"shots_in_vol_{z}"] = rk(r[f"shots_in_{z}"])
        p[f"shots_target_pct_{z}"] = rk(r[f"shots_in_{z}"] / r[f"shots_{z}"])
        p[f"target_goal_pct_{z}"] = rk(r[f"goals_{z}"] / r[f"shots_in_{z}"])
    # cross -> key pass -> assist (stessa logica dei tiri: volume + % di conversione)
    cross_tot = r["crossfatti"] + r["crosssbagliati"]
    p["cross_kp_vol"] = rk(r["cross_keypass"])
    p["cross_kp_pct"] = rk(r["cross_keypass"] / cross_tot)
    p["cross_ast_vol"] = rk(r["cross_assist"])
    p["cross_ast_pct"] = rk(r["cross_assist"] / r["cross_keypass"])
    # possesso perso per metà campo: percentile invertito (100 = perde meno palloni), cosi' "piu' alto = meglio"
    p["secure_def"] = 1 - rk(r["poss_lost_def"])
    p["secure_att"] = 1 - rk(r["poss_lost_att"])
    p["tb_vol"] = rk(r["throughball_successful"] + r["throughball_unsuccessful"])
    p["tb_pct"] = rk(r["throughball_successful"] / (r["throughball_successful"] + r["throughball_unsuccessful"]))
    p["kpass_vol"] = rk(r["keypass"])
    p["kpass_pct"] = rk(r["assist"] / r["keypass"])

    p["prog_vol"] = rk(r["prog_totali"])
    p["prog_pct"] = rk(r["prog_riusciti_total"] / r["prog_totali"])
    p["prog_carries"] = rk(r["Progressive Carries"])

    # duelli aerei separati per zona: volume e % di successo nella stessa zona
    for z, zk in (("def", "Dif"), ("att", "Att")):
        w, l_ = r[f"harlw_{z}"], r[f"harlost_{z}"]
        p[f"aerial_{z}_vol"] = rk(w + l_)
        p[f"aerial_{z}_pct"] = rk(w / (w + l_))
        # duelli a terra per zona (take-on riusciti + contrasti su dribbling + falli subiti vs persi): volume e %
        gw, gl = r[f"gdw_{z}"], r[f"gdl_{z}"]
        p[f"ground_{z}_vol"] = rk(gw + gl)
        p[f"ground_{z}_pct"] = rk(gw / (gw + gl))
    p["xt_pass"] = rk(r["xT_pass"])
    p["xt_carry"] = rk(r["xT_carry"])

    box_tot = r["passaggi_in_area_riusciti"] + r["passaggi_in_area_sbagliati"]
    p["box_vol"] = rk(box_tot)
    p["box_pct"] = rk(r["passaggi_in_area_riusciti"] / box_tot)
    p["carries_box"] = rk(r["Carries in Box"])

    p["shots_vol"] = rk(r["shots"])
    p["shots_in_vol"] = rk(r["shots_in"])
    p["shots_target_pct"] = rk(r["shots_in"] / r["shots"])
    p["target_goal_pct"] = rk(r["goals"] / r["shots_in"])

    # tiri per zona/parte del corpo: stessa logica dei tiri totali (tiri + %porta, porta + %gol),
    # poi media dei due joint -> una metrica aggregata per ognuna delle 4 categorie
    for z in SHOT_ZONES:
        p[f"shots_vol_{z}"] = rk(r[f"shots_{z}"])
        p[f"shots_in_vol_{z}"] = rk(r[f"shots_in_{z}"])
        p[f"shots_target_pct_{z}"] = rk(r[f"shots_in_{z}"] / r[f"shots_{z}"])
        p[f"target_goal_pct_{z}"] = rk(r[f"goals_{z}"] / r[f"shots_in_{z}"])

    p["rec_prog"] = rk(r["passaggi_prog_ric"])
    p["rec_box"] = rk(r["passaggi_box_ric"])
    p["rec_all"] = rk(r["passaggi_ric"])

    # i percentili indefiniti (0/0) valgono 0, come nel notebook
    P = pd.DataFrame(p).fillna(0)
    avg2 = lambda a, b: P[a] * 0.5 + P[b] * 0.5  # noqa: E731
    # metrica aggregata per zona/parte del corpo (4 in tutto): media di
    # (tiri + % in porta), (tiri in porta + % gol), tutte riferite a quella zona
    cross_agg = (  # cross (vol + %) + cross key pass (vol + %) + cross assist (vol + %)
        avg2("cross_vol", "cross_pct") + avg2("cross_kp_vol", "cross_kp_pct") + avg2("cross_ast_vol", "cross_ast_pct")
    ) / 3
    shot_agg = {
        z: (avg2(f"shots_vol_{z}", f"shots_target_pct_{z}") + avg2(f"shots_in_vol_{z}", f"target_goal_pct_{z}")) / 2
        for z in (*SHOT_ZONES, *SHOT_SOURCES)
    }
    err_agg = avg2("err_vol", "err_shot_pct")

    # ---------------- 9 score (media di percentili -> ri-percentile 0-100) -------------
    raw = {
        "score_box_defending": (
            P.clearances_head + P.clearances_foot + P.shots_blocked + P.pass_blocked + P.cross_blocked
            + (1 - err_agg)  # errori (volume + % che portano a un tiro): effetto negativo
        ) / 6,
        "score_deep_ballwinning": (
            P.Interception_Difence + P.BallRecovery_Difence + P.Tackle_Difence
            + P.secure_def  # possesso perso in metà difensiva: effetto negativo
        ) / 4,
        "score_high_turnovers": (
            P.Interception_Attacking + P.BallRecovery_Attacking + P.Tackle_Attacking
            + P.secure_att  # possesso perso in metà offensiva: effetto negativo
        ) / 4,
        "score_duelling": (
            P.foul_balance + avg2("takeons", "takeons_pct") + avg2("smotakl", "smotakl_pct")
            + avg2("aerial_def_vol", "aerial_def_pct") + avg2("aerial_att_vol", "aerial_att_pct")
            + avg2("tackling_vol", "tackling_pct")
            + avg2("ground_def_vol", "ground_def_pct") + avg2("ground_att_vol", "ground_att_pct")
        ) / 8,
        "score_passing": (
            avg2("short_vol", "short_pct") + avg2("medium_vol", "medium_pct")
            + avg2("long_vol", "long_pct") + avg2("fwd_vol", "fwd_pct") + avg2("bwd_vol", "bwd_pct")
            + P.rec_all
        ) / 6,
        "score_progression": (avg2("prog_vol", "prog_pct") + P.prog_carries + P.rec_prog) / 3,
        "score_creation": (
            cross_agg + avg2("tb_vol", "tb_pct") + avg2("kpass_vol", "kpass_pct")
            + P.xt_pass + P.xt_carry
            + avg2("chance_sp_vol", "chance_sp_pct") + avg2("chance_to_vol", "chance_to_pct")
            + avg2("chance_ca_vol", "chance_ca_pct") + avg2("xa_vol", "xa_diff")
        ) / 9,
        "score_penetration": (avg2("box_vol", "box_pct") + P.carries_box + P.rec_box) / 3,
        # 4 zone/parte del corpo + tiri dopo take-on + tiri dopo carry + Expected Goals
        "score_shooting": (sum(shot_agg.values()) + avg2("xg_vol", "xg_diff")) / 7,
    }
    ids = ["playerId", "name", "teamId", "position", "minuti_totali"] + [
        c for c in ("starts", "sub_apps", "age", "nationality") if c in s.columns]
    df_score = s[ids].copy()
    for col in SCORE_COLS:
        df_score[col] = raw[col].rank(pct=True) * 100
    df_score = df_score.sort_values("score_box_defending", ascending=False).reset_index(drop=True)
    df_score["role"] = df_score["position"].apply(get_role_label)

    # ---------------- percentili 'joint_' (volume + %) e 'vol_' (solo volume) ----------
    df_pct = s[ids].copy()
    joints = {
        "joint_Short_Pass": avg2("short_vol", "short_pct"),
        "joint_Medium_Pass": avg2("medium_vol", "medium_pct"),
        "joint_Long_Pass": avg2("long_vol", "long_pct"),
        "joint_Chance_Created_From_Set_Piece": avg2("chance_sp_vol", "chance_sp_pct"),
        "joint_Chance_Created_After_Take-On": avg2("chance_to_vol", "chance_to_pct"),
        "joint_Chance_Created_After_Carry": avg2("chance_ca_vol", "chance_ca_pct"),
        "joint_Expected_Goals": avg2("xg_vol", "xg_diff"),
        "joint_Expected_Assists": avg2("xa_vol", "xa_diff"),
        "joint_Shots_After_Take-On": shot_agg["to"],
        "joint_Shots_After_Carry": shot_agg["ca"],
        "joint_Forward_Pass": avg2("fwd_vol", "fwd_pct"),
        "joint_Backward_Pass": avg2("bwd_vol", "bwd_pct"),
        "joint_Cross": cross_agg,
        "joint_Through_Ball": avg2("tb_vol", "tb_pct"),
        "joint_Keypass": avg2("kpass_vol", "kpass_pct"),
        "joint_Progressive_Pass": avg2("prog_vol", "prog_pct"),
        "joint_Aerial_Duel_Dif._Half": avg2("aerial_def_vol", "aerial_def_pct"),
        "joint_Aerial_Duel_Att._Half": avg2("aerial_att_vol", "aerial_att_pct"),
        "joint_Ground_Duel_Dif._Half": avg2("ground_def_vol", "ground_def_pct"),
        "joint_Ground_Duel_Att._Half": avg2("ground_att_vol", "ground_att_pct"),
        "joint_Passes_into_Box": avg2("box_vol", "box_pct"),
        **{f"joint_Shooting_{SHOT_ZONE_LABELS[z]}": shot_agg[z] for z in SHOT_ZONES},
        "joint_Take-On": avg2("takeons", "takeons_pct"),
        "joint_Tackling": avg2("tackling_vol", "tackling_pct"),
        "joint_1vs1_Defending": avg2("smotakl", "smotakl_pct"),
    }
    vols = {
        "vol_Clearances_Head": P.clearances_head,
        "vol_Clearances_Foot": P.clearances_foot,
        "vol_Shots_Blocked": P.shots_blocked,
        "vol_Interception_Dif._Half": P.Interception_Difence,
        "vol_Ball_Recovery__Dif._Half": P.BallRecovery_Difence,
        "vol_Tackle_Won_Dif._Half": P.Tackle_Difence,
        "vol_Interception_Att._Half": P.Interception_Attacking,
        "vol_Ball_Recovery_Att._Half": P.BallRecovery_Attacking,
        "vol_Tackle_Won_Att._Half": P.Tackle_Attacking,
        "vol_Progressive_carry": P.prog_carries,
        "vol_Carries_into_Box": P.carries_box,
        "vol_Progressive_Pass_Received": P.rec_prog,
        "vol_Pass_into_Box_Received": P.rec_box,
        "vol_Pass_Received": P.rec_all,
        "vol_foul_balance": P.foul_balance,
        "vol_Cross_Blocked": P.cross_blocked,
        "vol_Pass_Blocked": P.pass_blocked,
        "vol_Pass_Expected_Threat": P.xt_pass,
        "vol_Carry_Expected_Threat": P.xt_carry,
        "joint_Errors_Leading_to_Shot": 1 - err_agg,  # errori (volume + % verso tiro), percentile invertito: 100 = meno errori
        "vol_Ball_Security_Dif._Half": P.secure_def,  # = percentile invertito del possesso perso
        "vol_Ball_Security_Att._Half": P.secure_att,
    }
    for k, v in {**joints, **vols}.items():
        df_pct[k] = v
    df_pct["role"] = df_pct["position"].apply(get_role_label)
    return df_score, df_pct


# ============================================================
# 2) PCA + GIOCATORI SIMILI
# ============================================================
# Distribuzione dei tocchi nel campo: quota di tocchi in 12 zone. Entra SOLO nella PCA di similarita'
# (NON negli archetipi) e non e' mostrata in elenchi/barre.
# Coordinate: x 0-100 verso la porta avversaria; y basso = destra, y alto = sinistra; d = |y-50|.
#   aree: x<=17 (difensiva) / x>=83 (offensiva) con d<=29 (larghezza area di rigore)
#   fuori area, per meta' campo (x<50 difensiva, x>=50 offensiva):
#     centro d<=10 | mezzi spazi 10<d<=30 | corridoi laterali d>30  (mezzi spazi e corridoi distinti dx/sx)
ZONE_NAMES = ("Def_Box", "Att_Box", "Def_Central", "Att_Central",
              "Def_Wide_R", "Def_Wide_L", "Att_Wide_R", "Att_Wide_L",
              "Def_HalfSpace_R", "Def_HalfSpace_L", "Att_HalfSpace_R", "Att_HalfSpace_L")
ZONE_WEIGHT = 8.0        # peso complessivo del blocco zone, in "numero equivalente di feature" (1 feature = 1)
BOX_DEPTH, BOX_HALF_WIDTH = 17.0, 29.0
CENTRAL_HALF_WIDTH, HALFSPACE_HALF_WIDTH = 10.0, 30.0


def touch_zone_ids(x, y) -> np.ndarray:
    """Indice (0-11, vedi ZONE_NAMES) della zona di ciascun tocco."""
    x = np.asarray(x, float); y = np.asarray(y, float); d = np.abs(y - 50.0)
    att = (x >= 50.0).astype(int)
    left = (y > 50.0).astype(int)
    wide = 4 + 2 * att + left
    half = 8 + 2 * att + left
    zid = np.where(d <= CENTRAL_HALF_WIDTH, 2 + att, np.where(d <= HALFSPACE_HALF_WIDTH, half, wide))
    in_box = d <= BOX_HALF_WIDTH
    zid = np.where((x <= BOX_DEPTH) & in_box, 0, np.where((x >= 100 - BOX_DEPTH) & in_box, 1, zid))
    return zid.astype(int)


def touch_zone_matrix(ds_touches: pd.DataFrame, player_ids) -> np.ndarray:
    """Matrice (giocatori x 12 zone) con la quota dei tocchi di ogni giocatore in ciascuna zona."""
    t_ = ds_touches.dropna(subset=["x", "y"])
    zid = touch_zone_ids(t_["x"].to_numpy(), t_["y"].to_numpy())
    counts = pd.crosstab(t_["playerId"].to_numpy(), zid).reindex(columns=range(len(ZONE_NAMES)), fill_value=0)
    counts = counts.reindex(list(player_ids), fill_value=0).to_numpy(float)
    tot = counts.sum(1, keepdims=True)
    return np.divide(counts, tot, out=np.zeros_like(counts), where=tot > 0)


def fit_pca(df_pct: pd.DataFrame, zones: np.ndarray | None = None):
    """PCA sulle feature percentili. Se `zones` e' dato (distribuzione dei tocchi), si aggiunge come blocco
    standardizzato con peso ZONE_WEIGHT (variabile 'nascosta': non compare in nessun elenco)."""
    feats = [c for c in df_pct.columns if c.startswith(("vol_", "joint_"))]
    X = StandardScaler().fit_transform(df_pct[feats].fillna(0))
    if zones is not None:
        Z = StandardScaler().fit_transform(zones) * np.sqrt(ZONE_WEIGHT / zones.shape[1])
        X = np.hstack([X, Z])
    n = min(PCA_COMPONENTS, X.shape[0], X.shape[1])
    pca = PCA(n_components=n, random_state=PCA_SEED)
    comps = pca.fit_transform(X)
    return comps, pca.explained_variance_ratio_.sum(), pca.explained_variance_ratio_


def find_similar_players(df_pct, comps, player_id: int, top_n=5, only_shared_roles=True):
    """Similarita' = distanza euclidea sulle componenti PCA, scalata 0-100."""
    idx = df_pct.index[df_pct["playerId"] == player_id]
    if len(idx) == 0:
        return None
    i = df_pct.index.get_loc(idx[0])
    dist = euclidean_distances(comps[[i]], comps).ravel()
    cand = df_pct[["playerId", "name", "position", "teamId", "role"]].copy()
    cand["distance"] = dist
    cand = cand.drop(index=idx[0])
    max_dist = cand["distance"].max()
    cand["similarity_score"] = 100.0 if max_dist == 0 else 100 * (1 - cand["distance"] / max_dist)
    cand["similarity_score"] = cand["similarity_score"].round(1)
    cand["distance"] = cand["distance"].round(3)
    cand = cand.sort_values("distance")
    if only_shared_roles:
        cand = cand[cand["role"] == df_pct.loc[idx[0], "role"]]
    out = cand.head(top_n)[["name", "position", "teamId", "distance", "similarity_score"]].reset_index(drop=True)
    out.index += 1
    return out


# ============================================================
# 3) LOGHI
# ============================================================
@lru_cache(maxsize=None)
def load_team_logo(team_id):
    from PIL import Image

    try:
        url = f"https://d2zywfiolv4f83.cloudfront.net/img/teams/{int(float(team_id))}.png"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return np.array(Image.open(io.BytesIO(resp.read())).convert("RGBA"))
    except Exception:  # noqa: BLE001
        return None


# ============================================================
# 4) REPORT
# ============================================================
# Font: viene usato il primo disponibile nell'elenco. Con --font NOME o --font-dir CARTELLA
# (file .ttf/.otf, es. Montserrat/Poppins scaricati da Google Fonts) puoi sceglierne uno tuo.
FONT_CANDIDATES = ["Montserrat", "Poppins", "Inter", "Roboto", "Fira Sans", "DM Sans",
                   "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
FONT_FAMILIES = list(FONT_CANDIDATES)
FIG_W, FIG_H = 9.0, 12.6  # pollici (piu' alta che larga)


def setup_font(font: str | None = None, font_dir: Path | None = None) -> list[str]:
    from matplotlib import font_manager as fm

    global FONT_FAMILIES
    if font_dir:
        for pattern in ("*.ttf", "*.otf"):
            for f in Path(font_dir).glob(pattern):
                fm.fontManager.addfont(str(f))
    # un font e' utilizzabile solo se ha sia un peso normale sia un grassetto
    weights: dict[str, list[int]] = {}
    for f in fm.fontManager.ttflist:
        weights.setdefault(f.name, []).append(int(f.weight) if str(f.weight).isdigit() else 400)
    available = {n for n, w in weights.items() if any(x <= 500 for x in w) and any(x >= 600 for x in w)}
    if font and font not in available:
        print(f"  ! font '{font}' non trovato, uso il primo disponibile dell'elenco", file=sys.stderr)
    wanted = ([font] if font else []) + FONT_CANDIDATES
    FONT_FAMILIES = [f for f in wanted if f in available and f != "DejaVu Sans"] + ["DejaVu Sans"]  # DejaVu = fallback per i glifi mancanti (■, °)
    return FONT_FAMILIES


def _legend_row(fig, ax, items, fontsize=7, y=1.035):
    """Legenda (quadratino colorato + testo) allineata a destra, in linea col titolo del pannello."""
    renderer = fig.canvas.get_renderer()
    k = 72.0 / fig.dpi
    off = 0.0
    for label, color in reversed(items):
        t = ax.annotate(label, xy=(1.0, y), xycoords="axes fraction", xytext=(-off, 0), textcoords="offset points",
                        ha="right", va="bottom", fontsize=fontsize, color=MUTED)
        off += t.get_window_extent(renderer).width * k + 3
        ax.annotate("■", xy=(1.0, y), xycoords="axes fraction", xytext=(-off, 0), textcoords="offset points",
                    ha="right", va="bottom", fontsize=fontsize + 1, color=color)
        off += 9 + 8


BG, TEXT, MUTED = "#ffffff", "#141414", "#5b5b5b"
GRID, BAR_BG, LINE = "#e4e4e4", "#ececec", "#d2d2d2"
DEFAULT_ACCENT = "#ffb300"


def _luminance(color) -> float:
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(color)
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4  # noqa: E731
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _mix(hex_a: str, hex_b: str, t: float) -> str:
    """Miscela hex_a con hex_b (t=0 -> a, t=1 -> b)."""
    from matplotlib.colors import to_hex, to_rgb

    a, b = np.array(to_rgb(hex_a)), np.array(to_rgb(hex_b))
    return to_hex(a * (1 - t) + b * t)


def dominant_color(logo, default: str = DEFAULT_ACCENT) -> str:
    """
    Colore prevalente del logo: ignora trasparenze, bianchi, neri e grigi, poi prende il colore
    piu' frequente (quantizzato) tra quelli vivaci. Se il logo e' solo bianco/nero/grigio usa
    il colore piu' frequente non bianco; in mancanza di tutto, il default.
    Il colore viene poi riportato in un intervallo di luminosita' leggibile su sfondo bianco.
    """
    from matplotlib.colors import hsv_to_rgb, rgb_to_hsv, to_hex

    if logo is None:
        return default
    px = np.asarray(logo).reshape(-1, logo.shape[-1]).astype(float)
    if px.shape[1] == 4:
        px = px[px[:, 3] > 200]
    rgb = px[:, :3]
    if len(rgb) == 0:
        return default
    mx, mn = rgb.max(1), rgb.min(1)
    sat = (mx - mn) / np.maximum(mx, 1)
    keep = (sat > 0.35) & (mx > 60) & (mn < 225)          # colori vivaci
    if keep.sum() < 20:
        # logo senza colori vivaci (es. bianconero): se prevale lo scuro, grigio antracite
        if (mx <= 90).mean() > 0.30:
            return "#383838"
        keep = (mx > 40) & (mn < 235)
        if keep.sum() < 20:
            return default
    sel = rgb[keep]
    q = (sel // 32).astype(int)
    key = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    top = np.bincount(key).argmax()
    r, g, b = sel[key == top].mean(0) / 255
    h, s, v = rgb_to_hsv([r, g, b])
    v = float(np.clip(v, 0.35, 0.95))                      # ne' troppo scuro ne' troppo chiaro
    if sat[keep].mean() > 0.25:
        s = float(np.clip(s, 0.45, 1.0))
    return to_hex(hsv_to_rgb([h, s, v]))


def _fit_margins(fig, gs, axes, pad: float = 0.025, tries: int = 4):
    """Regola left/right del GridSpec in base all'ingombro reale (tight bbox) di assi, testi e loghi."""
    inv = fig.transFigure.inverted()
    for _ in range(tries):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [a.get_tightbbox(renderer).transformed(inv) for a in axes]
        x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
        d_left, d_right = x0 - pad, (1 - pad) - x1
        if abs(d_left) < 0.004 and abs(d_right) < 0.004:
            break
        gs.update(left=gs.left - d_left, right=gs.right + d_right)


def _pretty(col: str) -> str:
    return col.replace("vol_", "").replace("joint_", "").replace("_", " ").title()


def _short_name(name: str) -> str:
    parts = str(name).split()
    return name if len(parts) < 2 else f"{parts[0][0]}. {' '.join(parts[1:])}"


# ------------------------------------------------------------------
# Costruzione comune ai due report (stessa grafica, stesse dimensioni)
# ------------------------------------------------------------------
RADAR_SHIFT = 0.04   # spostamento verso il basso del radar (frazione dell'altezza della cella)
RADAR_NUM_INWARD = 8   # punti di cui il numero dello score e' spostato verso il centro rispetto al bordo
RADAR_SCALE = 1.12   # ingrandimento del radar rispetto alla cella della griglia
LOGO_HEADER_PT = 54   # altezza logo in testata (punti)
LOGO_SIMILAR_PT = 14  # altezza logo nei giocatori simili (punti)
WIDTH_RATIOS = [1.0, 1.0]
HEIGHT_RATIOS = [2.3, 1.0, 1.0]


def _role_percentiles(df_pct: pd.DataFrame, role: str) -> pd.DataFrame:
    """Percentili 0-100 di ogni metrica tra i giocatori dello stesso ruolo (indice = quello di df_pct)."""
    peers = df_pct[df_pct["role"] == role]
    cols = [c for c in df_pct.columns if c.startswith(("vol_", "joint_"))]
    return peers[cols].rank(method="min").sub(1).div(len(peers)).mul(100)


def _build_ctx(player_id, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label, min_minutes, accent):
    row_score = df_score.loc[df_score["playerId"] == player_id].iloc[0]
    row_pct = df_pct.loc[df_pct["playerId"] == player_id].iloc[0]
    player = {
        "name": str(row_score["name"]),
        "position": str(row_score["position"]),
        "team": row_score["teamId"],
        "team_name": team_name(row_score["teamId"]),
        "league": team_league(row_score["teamId"]),
        "minutes": int(row_score["minuti_totali"]),
        "starts": int(row_score["starts"]) if "starts" in row_score.index and pd.notna(row_score["starts"]) else None,
        "subs": int(row_score["sub_apps"]) if "sub_apps" in row_score.index and pd.notna(row_score["sub_apps"]) else 0,
        "age": int(row_score["age"]) if "age" in row_score.index and pd.notna(row_score["age"]) and row_score["age"] > 0 else None,
        "nationality": str(row_score["nationality"]).strip() if "nationality" in row_score.index and pd.notna(row_score["nationality"]) else "",
    }
    logo = load_team_logo(player["team"])
    acc = accent or dominant_color(logo)
    role = get_role_label(row_score["position"])
    return SimpleNamespace(
        player_id=player_id, player=player, logo=logo, role=role,
        accent=acc, accent_soft=_mix(acc, "#ffffff", 0.82),
        on_accent="#ffffff" if _luminance(acc) < 0.42 else "#141414",
        row_score=row_score, row_pct=row_pct, df_score=df_score, df_pct=df_pct, df_pct_sim=df_pct_sim,
        comps=comps, touches=ds_touches[ds_touches["playerId"] == player_id],
        peers_pct=df_pct[df_pct["role"] == role], all_touches=ds_touches, n_sample=n_sample, update_label=update_label,
        min_minutes=min_minutes,
    )


def _new_figure(ctx, height_ratios=None):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({
        "font.family": FONT_FAMILIES, "text.color": TEXT, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": LINE,
    })
    H = FIG_H
    ctx.H = H
    ctx.head_y0 = 1 - (0.19 + 0.05 + 1.0) / H               # testata: 1.0 pollice
    ctx.fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=BG)
    ctx.gs = GridSpec(3, 2, figure=ctx.fig, height_ratios=height_ratios or HEIGHT_RATIOS, width_ratios=WIDTH_RATIOS,
                      hspace=0.34, wspace=0.12, left=0.06, right=0.965, top=ctx.head_y0 - 0.62 / H, bottom=1.2 / H)
    return ctx.fig, ctx.gs


def _clean_ax(ax):
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _panel_title(ctx, ax, title, subtitle=None):
    """Quadratino colorato + titolo in maiuscolo, sottotitolo a destra (offset in punti: indipendente dalla larghezza)."""
    kw = dict(xycoords="axes fraction", textcoords="offset points", va="bottom", annotation_clip=False)
    ax.annotate("■", xy=(0.0, 1.035), xytext=(0, 0), ha="left", fontsize=8, color=ctx.accent, **kw)
    ax.annotate(title, xy=(0.0, 1.035), xytext=(14, 0), ha="left", fontsize=10, fontweight="bold", color=TEXT, **kw)
    if subtitle:
        ax.annotate(subtitle, xy=(1.0, 1.035), xytext=(0, 0), ha="right", fontsize=7, color=MUTED, **kw)


def _draw_header(ctx):
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    from matplotlib.patches import Rectangle

    fig, H, p = ctx.fig, ctx.H, ctx.player
    fig.add_artist(Rectangle((0, 1 - 0.19 / H), 1, 0.19 / H, transform=fig.transFigure, color=ctx.accent, lw=0))
    ax = fig.add_axes([0.0, ctx.head_y0, 1.0, 1.0 / H])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    text_x = 0.045
    if ctx.logo is not None:
        ax.add_artist(AnnotationBbox(OffsetImage(ctx.logo, zoom=LOGO_HEADER_PT / max(ctx.logo.shape[0], 1)),
                                     (0.07, 0.5), frameon=False, pad=0.0, box_alignment=(0.5, 0.5),
                                     xycoords=ax.transAxes))
        text_x = 0.125
    ax.text(text_x, 0.50, p["name"], fontsize=24, fontweight="bold", color=TEXT, va="center", ha="left")
    start_txt = f'Start {p["starts"]}({p["subs"]})' if p["starts"] is not None else ""
    bio = " · ".join(x for x in (p["nationality"], f'{p["age"]} y/o' if p["age"] else "") if x)
    where = "  ·  ".join(x for x in (bio, p["team_name"], p["league"], start_txt, f'{p["minutes"]} min') if x)
    ax.text(text_x, 0.09, where, fontsize=10, color=MUTED, va="center", ha="left")
    ax.text(0.955, 0.50, ctx.role.upper(), fontsize=11, fontweight="bold", color=ctx.on_accent, va="center",
            ha="right", bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.6", fc=ctx.accent, ec="none"))
    ax.text(0.955, 0.09, p["position"], fontsize=9, color=MUTED, va="center", ha="right")
    fig.add_artist(plt.Line2D([0.04, 0.96], [ctx.head_y0 - 0.04 / H] * 2, color=LINE, linewidth=0.9,
                              transform=fig.transFigure))


def _draw_metric_bars(ctx, ax, rows, title, subtitle="vs same-role peers", muted=False, pitch=None, label_dy=0.55, label_fs=8):
    """
    rows: [{label, value (0-100), right (testo), marker (0-100 opzionale)}]
    La barra e' il valore del giocatore; il rombo bianco (se presente) e' la media di riferimento.
    """
    _clean_ax(ax)
    _panel_title(ctx, ax, title, subtitle)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xticks([]); ax.set_yticks([])
    if not rows:
        return
    ys = np.linspace(8.4, 0.9, len(rows)) if pitch is None else 8.4 - pitch * np.arange(len(rows))
    for r, y in zip(rows, ys):
        ax.text(0.25, y + label_dy, r["label"], fontsize=label_fs, fontweight="bold", color=TEXT, va="bottom", ha="left")
        ax.text(9.5, y + 0.55, r["right"], fontsize=6.8, color=MUTED, va="bottom", ha="right")
        ax.barh(y, 9.2, height=0.36, left=0.25, color=BAR_BG, edgecolor="none", zorder=1)
        ax.barh(y, 9.2 * (r["value"] / 100), height=0.36, left=0.25,
                color=_mix(ctx.accent, "#9a9a9a", 0.65) if muted else ctx.accent, edgecolor="none", zorder=3)
        if r.get("marker") is not None:
            ax.plot([0.25 + 9.2 * r["marker"] / 100], [y], marker="D", ms=4.6, mfc="#ffffff", mec=TEXT,
                    mew=0.9, zorder=5, clip_on=False)
        ax.text(9.65, y, f'{r["value"]:.0f}', va="center", ha="left", fontsize=8.5, color=TEXT, fontweight="bold")


def _draw_strength_zone(ctx, ax):
    from matplotlib.patches import Rectangle

    rank_series = ctx.rank_series
    x_col, y_col = rank_series.nlargest(2).index[:2]
    px = ctx.peers_pct[x_col].astype(float).values * 100
    py = ctx.peers_pct[y_col].astype(float).values * 100
    pl = (float(ctx.row_pct[x_col]) * 100, float(ctx.row_pct[y_col]) * 100)
    _clean_ax(ax)
    _panel_title(ctx, ax, "STRENGTH ZONE")
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103)
    mx_, my_ = np.mean(px), np.mean(py)
    ax.add_patch(Rectangle((mx_, my_), 103 - mx_, 103 - my_, color=ctx.accent_soft, lw=0, zorder=0))
    ax.scatter(px, py, s=22, c="#8d8d8d", alpha=0.55, edgecolors="#ffffff", linewidths=0.5, zorder=2)
    ax.scatter(*pl, s=95, c=ctx.accent, edgecolors=TEXT, linewidths=0.9, zorder=5)
    ax.annotate(ctx.player["name"].split()[-1], pl, xytext=(-7, -12), textcoords="offset points",
                ha="right", fontsize=6.8, fontweight="bold", color=TEXT, zorder=6)
    ax.set_xlabel(_pretty(x_col), fontsize=7.5, color=TEXT, fontweight="bold")
    ax.set_ylabel(_pretty(y_col), fontsize=7.5, color=TEXT, fontweight="bold")
    ax.tick_params(labelsize=6.5, colors=MUTED, length=0)
    ax.axhline(my_, color="#6b6b6b", ls="--", lw=0.7, alpha=0.8)
    ax.axvline(mx_, color="#6b6b6b", ls="--", lw=0.7, alpha=0.8)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


SIM_BAR_END = 8.6  # x in cui finisce la barra nei giocatori simili (a destra resta spazio per il valore %)


def _draw_similar(ctx, ax):
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    fig = ctx.fig
    _clean_ax(ax)
    _panel_title(ctx, ax, "MOST SIMILAR PLAYERS", "similarity %  ·  per 100 touches")
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xticks([]); ax.set_yticks([])
    similar = find_similar_players(ctx.df_pct_sim, ctx.comps, ctx.player_id, top_n=5, only_shared_roles=True)
    if similar is None or similar.empty:
        ax.text(5, 5, "Nessun giocatore simile trovato", ha="center", va="center", fontsize=9, color=MUTED)
        return
    ys = np.linspace(8.4, 0.9, len(similar))                      # stessa griglia delle altre barre
    for y, (_, sim) in zip(ys, similar.iterrows()):
        # logo a sinistra della barra (centrato sulla barra); nome + squadra sopra la barra
        logo_sim = load_team_logo(sim["teamId"])
        if logo_sim is not None:
            ax.add_artist(AnnotationBbox(OffsetImage(logo_sim, zoom=LOGO_SIMILAR_PT / max(logo_sim.shape[0], 1)),
                                         (0.6, y), frameon=False, pad=0.02, box_alignment=(0.5, 0.5)))
            bar_left = 1.3
        else:
            bar_left = 0.25
        bar_w = SIM_BAR_END - bar_left
        name_txt = ax.text(bar_left, y + 0.3, sim["name"], fontsize=8, fontweight="bold", color=TEXT, va="bottom", ha="left")
        ax.annotate(team_name(sim["teamId"]), xy=(1, 0), xycoords=name_txt, xytext=(5, 0.5), textcoords="offset points",
                    fontsize=6.8, color=MUTED, va="bottom", ha="left")
        score = float(sim["similarity_score"])
        ax.barh(y, bar_w, height=0.36, left=bar_left, color=BAR_BG, edgecolor="none", zorder=1)
        ax.barh(y, bar_w * (score / 100), height=0.36, left=bar_left, color=ctx.accent, edgecolor="none", zorder=3)
        ax.text(SIM_BAR_END + 0.2, y, f"{score:.0f}%", va="center", ha="left", fontsize=8.5, color=TEXT, fontweight="bold")


def _finalize(ctx, axes, out_path: Path, dpi: int):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, H = ctx.fig, ctx.H
    _fit_margins(fig, ctx.gs, axes)  # margini automatici: contenuto a ~2.5% dai bordi
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.62 / H] * 2, color=LINE, linewidth=0.8, transform=fig.transFigure))
    fig.text(0.5, 0.34 / H,
             f"Sample: outfield players (GK excluded) with at least {ctx.min_minutes} minutes played  |  "
             f"Sample size: {ctx.n_sample}",
             ha="center", va="bottom", fontsize=6.8, color="#444444", fontweight="bold")
    fig.text(0.5, 0.13 / H,
             f"Data from Whoscored.com  |  Top5 Leagues {SEASON}  -  UPDATE: {ctx.update_label}  |  "
             f"Normalization per {MINUTES_UNIT} minutes (similarity: per {TOUCH_UNIT} touches)  |  {HANDLE}",
             ha="center", va="bottom", fontsize=6.3, color="#7a7a7a")
    fig.add_artist(Rectangle((0, 0), 1, 0.05 / H, transform=fig.transFigure, color=ctx.accent, lw=0))
    fig.savefig(out_path, dpi=dpi, facecolor="white", edgecolor="none", bbox_inches="tight")
    plt.close(fig)
    return out_path


def _prepare_peer_ranks(ctx):
    pct_cols = [c for c in ctx.df_pct.columns if c.startswith(("vol_", "joint_"))]
    ranks, pos = {}, {}
    for col in pct_cols:
        vals, v = ctx.peers_pct[col].astype(float), float(ctx.row_pct[col])
        ranks[col] = (vals < v).mean()
        pos[col] = int((vals > v).sum() + 1)
    ctx.rank_series, ctx.peer_rank_pos = pd.Series(ranks), pos


# ------------------------------------------------------------------
# REPORT 1: profilo
# ------------------------------------------------------------------
def _draw_radar(ctx, ax, params, vals, peer_vals):
    """Radar mplsoccer: niente scala 0-100 e niente valori numerici, solo i nomi delle metriche."""
    from mplsoccer import Radar

    n = len(params)
    low, high = [0] * n, [100] * n
    radar = Radar(params, low, high, lower_is_better=[], round_int=[False] * n, num_rings=5,
                  ring_width=1, center_circle_radius=0.3)
    radar2 = Radar(params, low, high, lower_is_better=[], round_int=[False] * n, num_rings=5,
                   ring_width=0.9, center_circle_radius=0.3)
    radar.setup_axis(ax=ax)
    ax.set_facecolor(BG)
    radar.draw_circles(ax=ax, facecolor="white", edgecolor=BAR_BG, linestyle="-")
    radar.spoke(ax=ax, color=BAR_BG, linestyle="-", zorder=1, lw=0.6)
    res = radar.draw_radar_compare(
        vals, peer_vals, ax=ax,
        kwargs_radar={"facecolor": ctx.accent, "alpha": 0.55, "edgecolor": ctx.accent, "lw": 2},
        kwargs_compare={"facecolor": "#4a4a4a", "alpha": 0.15, "edgecolor": "#222222", "lw": 1.1, "linestyle": "--"},
    )
    # punti del bordo esterno (valore 100) lungo ogni spoke: poligono "tutto 100" disegnato e subito rimosso
    n_before = len(ax.patches)
    radar.draw_radar_compare([100] * n, [100] * n, ax=ax, kwargs_radar={"alpha": 0}, kwargs_compare={"alpha": 0})
    edge = None
    for pt in ax.patches[n_before:]:
        try:
            xy = np.asarray(pt.get_xy(), dtype=float)[:n]
            if xy.shape == (n, 2):
                edge = xy
        except Exception:  # noqa: BLE001
            pass
    for pt in list(ax.patches[n_before:]):
        pt.remove()
    if edge is not None:   # numero dello score sul bordo del cerchio, spostato leggermente verso l'interno
        for (ex, ey), val in zip(edge, vals):
            norm = float(np.hypot(ex, ey)) or 1.0
            ax.annotate(f"{float(val):.0f}", (ex, ey), xytext=(-RADAR_NUM_INWARD * ex / norm, -RADAR_NUM_INWARD * ey / norm),
                        textcoords="offset points", ha="center", va="center", fontsize=7.5, fontweight="bold",
                        color=TEXT, zorder=12, annotation_clip=False)
    radar2.draw_param_labels(ax=ax, fontsize=8, color=TEXT, weight="bold")
    for sp in ax.spines.values():
        sp.set_visible(False)
    # ingrandisce leggermente il radar attorno al suo centro
    pos = ax.get_position()
    cx, cy, k = pos.x0 + pos.width / 2, pos.y0 + pos.height / 2 - RADAR_SHIFT * pos.height, RADAR_SCALE
    ax.set_position([cx - pos.width * k / 2, cy - pos.height * k / 2, pos.width * k, pos.height * k])


def make_report(player_id: int, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label, dpi,
                out_path: Path, accent: str | None = None, min_minutes: int = 0):
    from matplotlib.colors import LinearSegmentedColormap
    from mplsoccer import VerticalPitch

    ctx = _build_ctx(player_id, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label,
                     min_minutes, accent)
    _prepare_peer_ranks(ctx)
    n_peers = len(ctx.peers_pct)

    def peer_avg_pct(c):
        """Media dei percentili (vs tutto il campione) dei giocatori dello stesso ruolo: il rombo 'peer'."""
        allv = df_pct[c].astype(float).to_numpy()
        pv = ctx.peers_pct[c].astype(float).to_numpy()
        return float(np.mean([(allv < v).mean() * 100 for v in pv])) if len(pv) else None

    def prepare(cols, largest=True, with_marker=False):
        s_ = ctx.rank_series[[c for c in cols if c in ctx.rank_series.index]]
        s_ = s_.nlargest(5) if largest else s_.nsmallest(5)
        return [{
            "label": _pretty(c),
            "value": round((df_pct[c].astype(float) < float(ctx.row_pct[c])).mean() * 100),
            "right": f"{ctx.peer_rank_pos[c]}° / {n_peers}",
            "marker": peer_avg_pct(c) if with_marker else None,
        } for c in s_.index]

    prepare_top = prepare
    rows_low = prepare(list(ctx.rank_series.index), largest=False)
    rows_on, rows_out = prepare_top(ON_BALL, with_marker=True), prepare_top(OUT_OF_BALL, with_marker=True)

    # profilo (percentili degli score)
    params = [SCORE_LABELS[c] for c in SCORE_COLS]
    vals = [round((df_score[c].astype(float) < float(ctx.row_score[c])).mean() * 100) for c in SCORE_COLS]
    peers_score = df_score[df_score["role"] == ctx.role]
    peer_vals = []
    for c in SCORE_COLS:
        allv = df_score[c].astype(float)
        peer_vals.append(round(np.mean([(allv < v).mean() * 100 for v in peers_score[c].astype(float)])) if len(peers_score) else 50)

    fig, gs = _new_figure(ctx)
    ax_radar = fig.add_subplot(gs[0, 0]); ax_pitch = fig.add_subplot(gs[0, 1])
    ax_on = fig.add_subplot(gs[1, 0]); ax_out = fig.add_subplot(gs[1, 1])
    ax_sz = fig.add_subplot(gs[2, 0]); ax_sim = fig.add_subplot(gs[2, 1])

    _draw_header(ctx)

    _panel_title(ctx, ax_radar, "PROFILE")
    _draw_radar(ctx, ax_radar, params, vals, peer_vals)
    _legend_row(fig, ax_radar, [(ctx.player["name"].split()[-1], ctx.accent), (f"avg. {ctx.role.lower()}", "#b5b5b5")])

    # heatmap (linee del campo in primo piano)
    heat_cmap = LinearSegmentedColormap.from_list("team_heatmap", ["#ffffff", _mix(ctx.accent, "#ffffff", 0.45), ctx.accent], N=256)
    pitch = VerticalPitch(pitch_type="opta", pitch_color="#ffffff", line_color="#4a4a4a", linewidth=0.9, line_zorder=5)
    pitch.draw(ax=ax_pitch)
    _panel_title(ctx, ax_pitch, "HEATMAP")
    tpg = len(ctx.touches) / (ctx.player["minutes"] / 90) if ctx.player["minutes"] > 0 else 0
    ax_pitch.text(1.0, 1.035, f"{tpg:.1f} touches per 90", transform=ax_pitch.transAxes, fontsize=6.5, color=MUTED,
                  ha="right", va="bottom")
    if not ctx.touches.empty:
        stat = pitch.bin_statistic(ctx.touches.x, ctx.touches.y, statistic="count", bins=(6, 5), normalize=True)
        pitch.heatmap(stat, ax=ax_pitch, cmap=heat_cmap, edgecolor="#ffffff", zorder=1)
    for sp in ax_pitch.spines.values():
        sp.set_visible(False)
    pitch.arrows(45, -5, 55, -5, color=MUTED, width=0.75, headwidth=5, clip_on=False, alpha=1, ax=ax_pitch)

    _draw_metric_bars(ctx, ax_on, rows_on, "IN POSSESSION")
    _draw_metric_bars(ctx, ax_out, rows_out, "OUT OF POSSESSION")
    _draw_strength_zone(ctx, ax_sz)
    _draw_metric_bars(ctx, ax_sim, rows_low, "AREAS TO IMPROVE", "lowest vs same-role peers", muted=True)
    return _finalize(ctx, [ax_radar, ax_pitch, ax_on, ax_out, ax_sz, ax_sim], out_path, dpi)


# ------------------------------------------------------------------
# REPORT 2: archetipo
# ------------------------------------------------------------------
ARCH_COMPONENTS = 6  # componenti PCA usate per il clustering (come nel notebook originale)

# Archetipi definiti sui cluster reali (PCA per 100 tocchi + distribuzione dei tocchi): id cluster -> (nome, descrizione)
ARCHETYPES = {
    "Attacking Midfielder": [
        ("Defensive-Duelling Delivery 10", "A hard-working number 10 who also defends: he wins tackles and ground duels in his own half and cuts passing lanes, then creates with crosses, set-piece deliveries and shots from distance, a creative player who still carries defensive duties."),
        ("Direct Dribbling Second Striker", "A direct, ball-carrying 10 who attacks the box: he drives into the area with the ball, dribbles past defenders and shoots or creates right after the take-on or the carry, drawing fouls and finishing from inside the box."),
        ("Connecting Possession 10", "The hub between midfield and attack: he receives constantly between the lines, keeps the ball safely with short, medium and forward passes, progresses play into the box and links the team, valuing control over direct dribbling."),
        ("Ball-Winning Defensive 10", "An attacking midfielder in a more defensive job: he clears, blocks shots, wins tackles and 1v1 duels, fights for aerial balls in the opposition's half and recovers possession, working as a pressing, combative player more than as a creator."),
    ],
    "Centre Back": [
        ("Progressive Ball-Playing CB", "The back line's playmaker: he receives constantly, keeps possession safely in his own half and starts attacks with short, medium, long and forward passes, stepping out with progressive carries that add expected threat from deep."),
        ("Proactive Tackling CB", "A front-foot defender who steps out of the line to tackle and win 1v1 and ground duels in his own half, then recycles possession safely with short and backward passes and holds it in the opposition's half."),
        ("Aggressive Advancing Stopper", "An aggressive stopper who defends high and far from goal: he leads in tackles and duels, recovers and intercepts in both halves, receives progressively and even shoots or crosses, a defender who leaves his line to attack the ball and the space."),
        ("Aerial Box-Defending Stopper", "A classic area defender who protects the box: he leads in head and foot clearances, blocks shots and wins aerial duels at both ends, a threat from set pieces with his head, using the ball simply and without leading the build-up."),
    ],
    "Full Back": [
        ("Deep Defensive Full Back", "A conservative full back who stays close to his own box: he blocks shots, clears with head and foot, tackles and wins aerial duels in his half, keeps possession safely with medium passes and rarely joins the attack."),
        ("Secure Build-Up Full Back", "A full back who builds from wide: he receives constantly, passes short, medium, long and forward with security, progresses with passes and carries, adds set-piece deliveries and keeps possession in both halves."),
        ("Box-Arriving Attacking Full Back", "An attacking full back who arrives in the box: he receives progressively and inside the area, carries into it, passes into it and creates key passes and expected assists, with a real shooting threat from open play."),
        ("Ball-Winning Pressing Full Back", "A combative full back who wins the ball high and low: he leads in 1v1 defending, tackles, ground duels, interceptions and recoveries in both halves, blocks passes and clears, defending on the front foot."),
    ],
    "Midfielder": [
        ("Deep-Lying Creative Playmaker", "A deep-lying passer who sets the tempo: he adds expected threat with long, forward and progressive passes, takes set pieces and crosses, creates chances and keeps the ball safely in his own half, the team's passing engine."),
        ("Tidy Possession Controller", "A calm controller of possession who keeps the ball moving with medium and short passes, stays secure in the opposition's half, adds interceptions, blocks and clearances but without leading in defending or in creation."),
        ("Screening Ball-Winning Destroyer", "A midfield destroyer who protects the defence: he leads in tackles, 1v1 and ground duels, interceptions, recoveries and blocked passes in his own half, wins aerial duels and clears, with a simple use of the ball."),
        ("Attacking Box-Arriving Midfielder", "A forward-running midfielder who attacks the box: he drives with the ball, carries into the area, receives progressively, shoots from inside it and creates key passes and chances after his carries and dribbles."),
    ],
    "Striker": [
        ("Aerial Target Forward", "A target forward who occupies the central defenders: he wins aerial duels at both ends, clears with the head, receives progressive passes and heads at goal, with a modest contribution from creation or dribbling."),
        ("Physical Pressing Forward", "A physical forward who leads the team's pressing: he wins tackles, 1v1 and ground duels in his own half, recovers and intercepts high up the pitch, wins aerial duels and blocks shots, defending more than he creates."),
        ("Creative Link-Up Forward", "A forward who drops and combines to create: he receives constantly, plays short, medium and forward passes with great security, progresses and passes into the box, carries with expected threat, a link more than a pure finisher."),
        ("Mobile Carrying Forward", "A mobile forward who attacks the defence with the ball: he carries into the box, creates expected threat, receives passes into the area and creates chances after his carries and take-ons, with crosses and key passes."),
    ],
    "Wing Back": [
        ("Secure Build-Up Wing Back", "A wing back who builds from the flank: he receives often, passes short, medium and backward with security, progresses with carries and passes into the box, and rarely loses the ball in his own half."),
        ("Combative Box-Arriving Wing Back", "A combative wing back who joins the attack: he wins tackles, 1v1 and ground duels, clears and intercepts, then arrives in the box with expected goals, foot shots from inside the area and through balls."),
        ("Dribbling Creative Wing Back", "A rare, creative wing back who attacks like a winger: he dribbles, carries into the box, creates key passes and chances after his carries and take-ons, shoots from distance and receives progressively in the final third."),
        ("Deep Defensive Wing Back", "A defensive wing back who stays compact: he clears with head and foot, wins 1v1 and ground duels, recoveries and aerial duels, blocks shots and passes and keeps the ball safely in the opposition's half."),
    ],
    "Winger": [
        ("Defensive Tracking Winger", "A winger who works back for the team: he clears, blocks passes, tackles, wins 1v1 duels and recovers possession in his own half, intercepts and keeps the ball safely, a defensive contribution above the role's average."),
        ("Ball-Dominant Carrying Winger", "A winger who is constantly involved: he receives most of the ball, keeps possession safely, passes short, medium and backward, then drives forward with carries into the box, expected threat and shots after carries."),
        ("Physical Aerial Winger", "A physical winger who attacks the box: he wins aerial duels at both ends, heads at goal, shoots from inside the area with expected goals and receives passes into it, adding ground duels and recoveries as well."),
        ("Creative Crossing Winger", "A creator from the flank: he leads in crossing and set-piece deliveries, adds expected threat and expected assists with his passing and creates chances after carries, with defensive duels and tackles as a secondary contribution."),
    ],
}

ARCHETYPE_NAMES = {r: {i: n for i, (n, _) in enumerate(v)} for r, v in ARCHETYPES.items()}
ARCHETYPE_DESCRIPTIONS = {r: {i: d for i, (_, d) in enumerate(v)} for r, v in ARCHETYPES.items()}


ARCH_FIXED_K = 4   # numero di archetipi per ruolo (stesso per tutti); None = scelta automatica con la silhouette (sotto)
ARCH_MIN_K, ARCH_MAX_K = 4, 7
ARCH_MAX_K_ROLE = {"Striker": 4, "Centre Back": 5}   # tetti piu' bassi per i ruoli dove i cluster sono poco caratterizzati
ARCH_PLAYERS_PER_K = 100  # tetto di k = 4 + giocatori del ruolo // 100 (max 7): WB 4, AM/ST 5, FB/Winger 6, CB/MF 7


def choose_optimal_k(X, role: str | None = None) -> int:
    """k scelto con la silhouette, con tetto proporzionale al numero di giocatori del ruolo (ruoli piccoli -> pochi
    archetipi, ruoli grandi -> piu' archetipi) e senza cluster troppo piccoli."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(X)
    if ARCH_FIXED_K is not None:
        return int(min(ARCH_FIXED_K, max(n - 1, 1)))
    if n < 15:
        return 2
    min_k = ARCH_MIN_K                                        # minimo 4 archetipi per ruolo
    max_k = int(np.clip(ARCH_MIN_K + n // ARCH_PLAYERS_PER_K, ARCH_MIN_K,
                         min(ARCH_MAX_K, ARCH_MAX_K_ROLE.get(role, ARCH_MAX_K))))   # +1 archetipo ogni ARCH_PLAYERS_PER_K giocatori
    max_k = min(max_k, n - 1)
    min_size = max(8, int(0.06 * n))                          # nessun cluster sotto il 6% del ruolo (min. 8 giocatori)
    scores = {}
    for k in range(min_k, max_k + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=15).fit_predict(X)
        if len(np.unique(labels)) >= 2 and np.bincount(labels).min() >= min_size:
            scores[k] = silhouette_score(X, labels)
    if not scores:
        return min_k
    best_k = max(scores, key=scores.get)
    for k in sorted(scores, reverse=True):          # a parita' (entro 0.02 di silhouette) preferisce piu' archetipi
        if scores[best_k] - scores[k] <= 0.02:
            return k
    return best_k


def compute_archetypes(df_pct_sim: pd.DataFrame, comps: np.ndarray, role: str) -> dict:
    """K-means (random_state=42, n_init=15) sulle prime 6 componenti PCA dei giocatori del ruolo, come nel notebook."""
    from sklearn.cluster import KMeans

    pos = np.where(df_pct_sim["role"].values == role)[0]
    X = comps[pos][:, :ARCH_COMPONENTS]
    if len(pos) < 8:
        labels, centroids, k = np.zeros(len(pos), int), X.mean(0, keepdims=True), 1
    else:
        k = choose_optimal_k(X, role)
        km = KMeans(n_clusters=k, random_state=42, n_init=15).fit(X)
        labels, centroids = km.labels_, km.cluster_centers_
    # i nomi sono legati all'ordine dei cluster: si usano solo se il numero di nomi coincide con k
    ok = len(ARCHETYPES.get(role, [])) == k
    nm = ARCHETYPE_NAMES.get(role, {}) if ok else {}
    ds = ARCHETYPE_DESCRIPTIONS.get(role, {}) if ok else {}
    names = [nm.get(c, f"Cluster {c + 1}") if k > 1 else role for c in range(k)]
    descs = [ds.get(c, "") if k > 1 else "" for c in range(k)]
    return {"pos": pos, "X": X, "labels": labels, "k": k, "centroids": centroids, "names": names, "descs": descs}


def archetype_membership(arch: dict, x_player: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Percentuali di appartenenza (somma 100): softmax di -distanza dai centroidi, come nel notebook originale."""
    from sklearn.metrics.pairwise import euclidean_distances

    if arch["k"] == 1:
        return np.array([1.0])
    d = euclidean_distances(x_player.reshape(1, -1), arch["centroids"])[0]
    w = np.exp(-d / temperature)
    return w / w.sum()


def _draw_role_pca(ctx, ax, arch, my_cluster, evr):
    """Mappa PCA del ruolo, zoom sull'archetipo del giocatore; niente valori sugli assi."""
    from matplotlib.patches import Polygon
    import matplotlib.transforms as mtr

    df_sim = ctx.df_pct
    names = df_sim["name"].values[arch["pos"]]
    pid_arr = df_sim["playerId"].values[arch["pos"]]
    P = arch["X"][:, :2]
    labels = arch["labels"]
    me = int(np.where(pid_arr == ctx.player_id)[0][0])
    member = labels == my_cluster

    _clean_ax(ax)
    _panel_title(ctx, ax, f"PLAYER MAP · {ctx.role.upper()}")
    _legend_row(ctx.fig, ax, [(arch["names"][my_cluster], ctx.accent), ("other archetypes", "#b5b5b5")])
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xticks([]); ax.set_yticks([])

    # zoom sull'archetipo (ma sempre includendo il giocatore)
    pts = P[member]
    x0, x1, y0, y1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
    mx, my = max(x1 - x0, 0.5) * 0.14, max(y1 - y0, 0.5) * 0.14
    ax.set_xlim(x0 - mx, x1 + mx); ax.set_ylim(y0 - my, y1 + my)
    # griglia leggera (linee verticali e orizzontali grigio chiaro), senza etichette ne' nomi degli assi PCA
    ax.set_xticks(np.linspace(x0 - mx, x1 + mx, 9)[1:-1]); ax.set_yticks(np.linspace(y0 - my, y1 + my, 7)[1:-1])
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.grid(True, color="#e6e6e6", lw=0.7)

    ax.scatter(P[~member, 0], P[~member, 1], s=22, c="#9a9a9a", alpha=0.45, edgecolors="#ffffff", linewidths=0.4, zorder=2)
    for c in range(arch["k"]):                                   # nome degli altri archetipi (se nella vista)
        if c == my_cluster:
            continue
        cx, cy = arch["centroids"][c][:2]
        if x0 - mx <= cx <= x1 + mx and y0 - my <= cy <= y1 + my:
            ax.text(cx, cy, arch["names"][c], fontsize=6.4, color="#7a7a7a", ha="center", va="center", zorder=3,
                    style="italic", bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="none", alpha=0.7))
    if len(pts) >= 3:
        try:
            from scipy.spatial import ConvexHull

            hull = pts[ConvexHull(pts).vertices]
            ax.add_patch(Polygon(hull, closed=True, fc=ctx.accent_soft, ec=ctx.accent, lw=1.0, ls="--", alpha=0.9, zorder=1))
        except Exception:  # noqa: BLE001
            pass
    ax.scatter(pts[:, 0], pts[:, 1], s=40, c=ctx.accent, edgecolors="#ffffff", linewidths=0.7, zorder=4)

    d_me = np.hypot(P[:, 0] - P[me, 0], P[:, 1] - P[me, 1])
    order = [i for i in np.argsort(d_me) if member[i] and i != me][:30]
    texts = [ax.text(P[i, 0], P[i, 1], _short_name(names[i]), fontsize=6.3, color=TEXT, zorder=6) for i in order]
    ax.scatter(*P[me], s=140, c=ctx.accent, edgecolors=TEXT, linewidths=1.3, zorder=7)
    texts.append(ax.text(P[me, 0], P[me, 1], names[me], fontsize=8.5, fontweight="bold", color=TEXT, zorder=8))
    cx, cy = arch["centroids"][my_cluster][:2]
    ax.text(cx, cy, "✕", fontsize=9, color=ctx.accent, ha="center", va="center", zorder=5, fontweight="bold")
    try:
        from adjustText import adjust_text

        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#8a8a8a", lw=0.4))
    except Exception:  # noqa: BLE001  (adjustText assente: etichette accanto al punto)
        for t in texts:
            t.set_ha("left"); t.set_va("bottom")
            t.set_transform(ax.transData + mtr.ScaledTranslation(4 / 72, 3 / 72, ctx.fig.dpi_scale_trans))


def _draw_membership(ctx, ax, arch, probs, my_cluster):
    _clean_ax(ax)
    _panel_title(ctx, ax, "ARCHETYPE FIT", "% membership")
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xticks([]); ax.set_yticks([])
    order = np.argsort(probs)[::-1][:4]
    ys = 8.0 - (2.4 if len(order) >= 4 else 3.4) * np.arange(len(order))
    for c, y in zip(order, ys):
        mine = c == my_cluster
        ax.text(0.2, y + 0.6, arch["names"][c], fontsize=8, fontweight="bold" if mine else "normal",
                color=TEXT if mine else MUTED, va="bottom", ha="left")
        ax.barh(y, 8.4, height=0.5, left=0.2, color=BAR_BG, edgecolor="none", zorder=1)
        ax.barh(y, 8.4 * probs[c], height=0.5, left=0.2, color=ctx.accent if mine else _mix(ctx.accent, "#ffffff", 0.55),
                edgecolor="none", zorder=3)
        ax.text(9.9, y, f"{probs[c] * 100:.0f}%", va="center", ha="right", fontsize=9, color=TEXT, fontweight="bold")


def _draw_description(ctx, ax, arch, my_cluster):
    import textwrap

    _clean_ax(ax)
    _panel_title(ctx, ax, "ARCHETYPE PROFILE")
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xticks([]); ax.set_yticks([])
    n_in = int((arch["labels"] == my_cluster).sum())
    ax.text(0.1, 9.0, arch["names"][my_cluster], fontsize=10, fontweight="bold", color=ctx.accent, va="top", ha="left")
    desc = arch["descs"][my_cluster] or f"Players grouped by similarity of playing style among {ctx.role.lower()}s."
    ax.text(0.1, 7.7, "\n".join(textwrap.wrap(desc, 68)), fontsize=7.0, color=TEXT, va="top", ha="left", linespacing=1.4)
    ax.text(0.1, 0.0, f"{n_in} of {len(arch['labels'])} {ctx.role.lower()}s belong to this archetype",
            fontsize=6.8, color=MUTED, va="bottom", ha="left", style="italic")


def role_percentiles(df_arch: pd.DataFrame, role: str) -> pd.DataFrame:
    """Percentile (0-1) di ogni feature calcolato SOLO tra i giocatori dello stesso ruolo, indicizzato per playerId."""
    feats = [c for c in df_arch.columns if c.startswith(("vol_", "joint_"))]
    sub = df_arch[df_arch["role"] == role].set_index("playerId")[feats].astype(float)
    return sub.rank(pct=True)


def distinctive_metrics(rp: pd.DataFrame, groups: list, g: int, n: int = 5) -> pd.DataFrame:
    """Metriche super caratterizzanti dell'archetipo g (groups = lista di liste di playerId, una per archetipo).
    Devono avere impatto POSITIVO nell'archetipo (media percentile tra pari ruolo alta) e pesare di piu' li' che negli altri:
      lift = media dell'archetipo - media di tutti gli altri giocatori del ruolo
      gap  = media dell'archetipo - media piu' alta tra gli altri archetipi (>0: e' il suo picco)
    Prima le metriche con media >= 0.60 e gap > 0, ordinate per (lift + gap) / 2; se non bastano si riempie con
    media >= 0.55 e poi con le restanti, ordinate per lift. Restituisce avg, lift, gap."""
    means = np.vstack([rp[rp.index.isin([int(i) for i in ids])].mean().to_numpy() for ids in groups])
    avg = pd.Series(means[g], index=rp.columns)
    others = np.delete(means, g, axis=0)
    gap = avg - pd.Series(others.max(0), index=rp.columns) if len(others) else avg * 0
    inside = rp.index.isin([int(i) for i in groups[g]])
    lift = avg - rp[~inside].mean()
    df = pd.DataFrame({"avg": avg, "lift": lift, "gap": gap})
    df["score"] = (df["lift"] + df["gap"]) / 2
    tier1 = df[(df["avg"] >= 0.60) & (df["gap"] > 0)].sort_values("score", ascending=False)
    rest = df.drop(tier1.index)
    tier2 = rest[rest["avg"] >= 0.55].sort_values("lift", ascending=False)
    tier3 = rest.drop(tier2.index).sort_values("lift", ascending=False)
    return pd.concat([tier1, tier2, tier3]).head(n)[["avg", "lift", "gap"]]


def make_report_archetype(player_id: int, df_score, df_pct, df_pct_sim, comps, comps_arch, evr, ds_touches, n_sample,
                          update_label, dpi, out_path: Path, accent: str | None = None, min_minutes: int = 0, df_arch=None):
    """df_arch = percentili su cui e' calcolata comps_arch (default: df_pct_sim, cioe' per 100 tocchi)."""
    df_arch = df_pct_sim if df_arch is None else df_arch
    ctx = _build_ctx(player_id, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label,
                     min_minutes, accent)
    _prepare_peer_ranks(ctx)

    arch = compute_archetypes(df_arch, comps_arch, ctx.role)
    pid_arr = df_arch["playerId"].values[arch["pos"]]
    me = int(np.where(pid_arr == player_id)[0][0])
    my_cluster = int(arch["labels"][me])
    probs = archetype_membership(arch, arch["X"][me])

    # metriche che piu' differenziano l'archetipo dagli altri; valori sempre in percentile tra i PARI RUOLO
    rp = role_percentiles(df_arch, ctx.role) * 100
    groups = [pid_arr[arch["labels"] == c] for c in range(arch["k"])]
    dm = distinctive_metrics(rp, groups, my_cluster, n=5)
    rows = [{"label": _pretty(c), "value": float(rp.loc[player_id, c]), "marker": float(r["avg"]),
             "right": f"archetype avg {r['avg']:.0f}"} for c, r in dm.iterrows()]

    fig, gs = _new_figure(ctx)
    ax_pca = fig.add_subplot(gs[0, :])
    ax_fit = fig.add_subplot(gs[1, 0]); ax_desc = fig.add_subplot(gs[1, 1])
    ax_met = fig.add_subplot(gs[2, 0]); ax_sim = fig.add_subplot(gs[2, 1])

    _draw_header(ctx)
    _draw_role_pca(ctx, ax_pca, arch, my_cluster, evr)
    _draw_membership(ctx, ax_fit, arch, probs, my_cluster)
    _draw_description(ctx, ax_desc, arch, my_cluster)
    _draw_metric_bars(ctx, ax_met, rows, "ARCHETYPE KEY METRICS", "bar: player vs role  ·  ◇ archetype avg")
    _draw_similar(ctx, ax_sim)
    return _finalize(ctx, [ax_pca, ax_fit, ax_desc, ax_met, ax_sim], out_path, dpi)


# ------------------------------------------------------------------
# REPORT 3 / 4: take-on e carry delle ali (confronto tra le ali + cosa succede dopo l'azione)
# ------------------------------------------------------------------
TAKEON_MIN_ATTEMPTS = 10  # tentativi minimi (totali di stagione) per comparire nello scatter delle ali
CARRY_MIN_COUNT = 30      # conduzioni minime (totali di stagione) per comparire nello scatter delle ali

# parametri dei due report: origin = suffisso delle colonne del dataset / valore di "origin" nel file eventi
SEQ_CFG = {
    "to": dict(tag="takeon", scatter_title="TAKE-ONS · WINGERS", after="AFTER TAKE-ON",
               xlab="Take-ons attempted per 90", ylab="Take-on success %"),
    "ca": dict(tag="carry", scatter_title="CARRIES · WINGERS", after="AFTER CARRY",
               xlab="Carries per 90", ylab="Progressive carries per 90"),
}


def _winger_table(ds: pd.DataFrame, df_score: pd.DataFrame) -> pd.DataFrame:
    """Una riga per ala del campione, con take-on, carry e tiri/chance dopo take-on e carry per 90 minuti."""
    cols = ["playerId", "tons", "tonss", "Carries", "Progressive Carries",
            "shots_to", "chance_to", "shots_ca", "chance_ca"]
    missing = [c for c in cols if c not in ds.columns]
    if missing:
        raise SystemExit(f"Il dataset non ha le colonne {missing}: rigenera dataset_finale.csv con build_dataset.py")
    w = df_score.loc[df_score["role"] == "Winger", ["playerId", "name", "teamId", "minuti_totali"]]
    w = w.merge(ds[cols], on="playerId", how="left").fillna(0)
    return _add_rates(w)


def _add_rates(w: pd.DataFrame) -> pd.DataFrame:
    n90 = (w["minuti_totali"] / MINUTES_UNIT).clip(lower=1e-9)
    w["att"] = w["tons"] + w["tonss"]
    w["att90"] = w["att"] / n90
    w["succ_pct"] = np.where(w["att"] > 0, w["tons"] / w["att"].replace(0, 1) * 100, np.nan)
    w["car"] = w["Carries"]
    w["car90"] = w["Carries"] / n90
    w["pcar90"] = w["Progressive Carries"] / n90
    for o in ("to", "ca"):
        w[f"shots90_{o}"] = w[f"shots_{o}"] / n90
        w[f"chances90_{o}"] = w[f"chance_{o}"] / n90
    return w


def _draw_seq_scatter(ctx, ax, wing, origin):
    cfg = SEQ_CFG[origin]
    _clean_ax(ax)
    _panel_title(ctx, ax, cfg["scatter_title"])
    if origin == "to":
        xc, yc, count, min_n, lab_min = "att90", "succ_pct", "att", TAKEON_MIN_ATTEMPTS, f"min. {TAKEON_MIN_ATTEMPTS} take-ons"
    else:
        xc, yc, count, min_n, lab_min = "car90", "pcar90", "car", CARRY_MIN_COUNT, f"min. {CARRY_MIN_COUNT} carries"
    pool = wing[wing[count] >= min_n]
    me = wing[wing["playerId"] == ctx.player_id]
    if me.empty:  # il giocatore non e' un'ala: lo aggiungiamo comunque
        me = _add_rates(pd.DataFrame([{"playerId": ctx.player_id, "name": ctx.player["name"],
                                       "minuti_totali": ctx.ds_player["minuti_totali"],
                                       **{c: ctx.ds_player[c] for c in ("tons", "tonss", "Carries", "Progressive Carries",
                                                                        "shots_to", "chance_to", "shots_ca", "chance_ca")}}]))
    ax.scatter(pool[xc], pool[yc], s=26, c="#9a9a9a", alpha=0.5, edgecolors="#ffffff", linewidths=0.4, zorder=2)
    if len(pool):
        ax.axvline(float(pool[xc].median()), color="#b5b5b5", lw=0.8, ls="--", zorder=1)
        ax.axhline(float(pool[yc].median()), color="#b5b5b5", lw=0.8, ls="--", zorder=1)
    ax.grid(True, color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(cfg["xlab"], fontsize=8.5, fontweight="bold", color=TEXT, labelpad=6)
    ax.set_ylabel(cfg["ylab"], fontsize=8.5, fontweight="bold", color=TEXT, labelpad=6)
    ax.tick_params(labelsize=7, colors=MUTED, length=0)
    if origin == "to":
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")

    texts = []
    lab = pool.assign(_s=pool[xc].rank(pct=True) + pool[yc].rank(pct=True)).nlargest(6, "_s")
    lab = lab[lab["playerId"] != ctx.player_id]
    for _, r in lab.iterrows():
        texts.append(ax.text(r[xc], r[yc], _short_name(r["name"]), fontsize=6.4, color="#5b5b5b", zorder=5))
    for _, r in me.iterrows():
        if pd.notna(r[yc]):
            ax.scatter(r[xc], r[yc], s=150, c=ctx.accent, edgecolors=TEXT, linewidths=1.3, zorder=7)
            texts.append(ax.text(r[xc], r[yc], ctx.player["name"], fontsize=8.5, fontweight="bold", color=TEXT, zorder=8))
    try:
        from adjustText import adjust_text

        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#8a8a8a", lw=0.4))
    except Exception:  # noqa: BLE001
        import matplotlib.transforms as mtr

        for tx in texts:
            tx.set_ha("left"); tx.set_va("bottom")
            tx.set_transform(ax.transData + mtr.ScaledTranslation(4 / 72, 3 / 72, ctx.fig.dpi_scale_trans))
    _legend_row(ctx.fig, ax, [(ctx.player["name"].split()[-1], ctx.accent), (f"wingers ({lab_min})", "#b5b5b5")])


def _half_pitch(ax):
    from mplsoccer import VerticalPitch

    pitch = VerticalPitch(pitch_type="opta", half=True, pitch_color="#ffffff", line_color="#4a4a4a", linewidth=0.9,
                          line_zorder=5)
    pitch.draw(ax=ax)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return pitch


def _carry_lines(pitch, ax, d, color):
    """Tratto della conduzione (dall'inizio al punto dell'azione successiva): linea tratteggiata sottile."""
    dd = d.dropna(subset=["cx0", "cy0"])
    for _, r in dd.iterrows():
        pitch.lines(r["cx0"], r["cy0"], r["x"], r["y"], ax=ax, color=color, lw=0.9, ls=(0, (2, 2)), alpha=0.7, zorder=3)


def _draw_seq_shots(ctx, ax, ev, origin):
    shots = ev[ev["kind"] == "shot"]
    pitch = _half_pitch(ax)
    goals = int(shots["goal"].sum()) if len(shots) else 0
    xg = float(shots["xg"].sum()) if len(shots) else 0.0
    _panel_title(ctx, ax, f"SHOTS {SEQ_CFG[origin]['after']}",
                 f"{len(shots)} shot{'s' if len(shots) != 1 else ''}  ·  {goals} goal{'s' if goals != 1 else ''}  ·  {xg:.2f} xG")
    if shots.empty:
        ax.text(50, 75, "no shots " + SEQ_CFG[origin]["after"].lower(), ha="center", va="center", fontsize=8, color=MUTED, zorder=6)
        return
    if origin == "ca":
        _carry_lines(pitch, ax, shots, "#9a9a9a")
    ng, g = shots[~shots["goal"]], shots[shots["goal"]]
    pitch.scatter(ng["x"], ng["y"], s=40 + ng["xg"].fillna(0.05) * 700, c=ctx.accent_soft, edgecolors=ctx.accent,
                  linewidths=1.2, alpha=0.9, ax=ax, zorder=6)
    pitch.scatter(g["x"], g["y"], s=60 + g["xg"].fillna(0.1) * 700, c=ctx.accent, edgecolors=TEXT, linewidths=1.2,
                  marker="*", ax=ax, zorder=7)
    items = [("goal", ctx.accent), ("no goal", ctx.accent_soft)]
    _legend_row(ctx.fig, ax, items, y=-0.07)


def _draw_seq_chances(ctx, ax, ev, origin):
    ch = ev[ev["kind"] == "chance"]
    pitch = _half_pitch(ax)
    ast = int(ch["goal"].sum()) if len(ch) else 0
    _panel_title(ctx, ax, f"CHANCES {SEQ_CFG[origin]['after']}", f"{len(ch)} key pass{'es' if len(ch) != 1 else ''}  ·  {ast} assist{'s' if ast != 1 else ''}")
    if ch.empty:
        ax.text(50, 75, "no chances created " + SEQ_CFG[origin]["after"].lower(), ha="center", va="center", fontsize=8,
                color=MUTED, zorder=6)
        return
    if origin == "ca":
        _carry_lines(pitch, ax, ch, "#9a9a9a")
    no, yes = ch[~ch["goal"]], ch[ch["goal"]]
    soft = _mix(ctx.accent, "#9a9a9a", 0.55)
    for d, col, w, z in ((no, soft, 1.6, 4), (yes, ctx.accent, 2.4, 6)):
        if len(d):
            pitch.arrows(d["x"], d["y"], d["endX"], d["endY"], width=w, headwidth=4.5, headlength=4.5, color=col,
                         alpha=0.85, ax=ax, zorder=z)
            pitch.scatter(d["x"], d["y"], s=22, c=col, edgecolors="#ffffff", linewidths=0.6, ax=ax, zorder=z + 1)
    _legend_row(ctx.fig, ax, [("assist", ctx.accent), ("key pass", soft)], y=-0.07)


def _draw_top10(ctx, ax, wing, col, title, unit):
    """Top 10 delle ali per `col` (per 90); il giocatore e' evidenziato, se fuori dalla top 10 compare in fondo col suo rank."""
    _clean_ax(ax)
    _panel_title(ctx, ax, title, f"top 10 wingers  ·  {unit}")
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xticks([]); ax.set_yticks([])
    w = wing[["playerId", "name", "teamId", col]].copy()
    if ctx.player_id not in set(w["playerId"]):
        w = pd.concat([w, pd.DataFrame([{"playerId": ctx.player_id, "name": ctx.player["name"],
                                         "teamId": ctx.player["team"], col: ctx.rates_90[col]}])], ignore_index=True)
    w = w.sort_values(col, ascending=False, kind="mergesort").reset_index(drop=True)
    w["rank"] = np.arange(1, len(w) + 1)
    top = w.head(10)
    me = w[w["playerId"] == ctx.player_id]
    rows = top if (ctx.player_id in set(top["playerId"])) else pd.concat([top, me])
    n = len(rows)
    vmax = max(float(top[col].max()), 1e-9)
    ys = np.linspace(9.3, 0.4, n)
    gap_done = False
    for i, ((_, r), y) in enumerate(zip(rows.iterrows(), ys)):
        is_me = r["playerId"] == ctx.player_id
        if i == 10 and not gap_done:
            ax.text(0.15, y + 0.62, "···", fontsize=7, color=MUTED, va="center", ha="left")
            gap_done = True
        ax.text(0.15, y, f'{int(r["rank"])}', fontsize=7, color=MUTED, va="center", ha="left")
        ax.text(0.9, y, _short_name(r["name"]), fontsize=7.2, color=TEXT, va="center", ha="left",
                fontweight="bold" if is_me else "normal")
        ax.text(3.5, y, team_name(r["teamId"]), fontsize=5.4, color=MUTED, va="center", ha="left", clip_on=True)
        ax.barh(y, 3.4, height=0.5, left=5.7, color=BAR_BG, edgecolor="none", zorder=1)
        ax.barh(y, 3.4 * float(r[col]) / vmax, height=0.5, left=5.7,
                color=ctx.accent if is_me else _mix(ctx.accent, "#bdbdbd", 0.62), edgecolor="none", zorder=3)
        ax.text(9.3, y, f"{float(r[col]):.2f}", fontsize=7.4, va="center", ha="left", color=TEXT,
                fontweight="bold" if is_me else "normal")


def make_report_sequence(origin: str, player_id: int, df_score, df_pct, df_pct_sim, comps, ds, ds_touches,
                         seq_events, n_sample, update_label, dpi, out_path: Path, accent: str | None = None,
                         min_minutes: int = 0):
    """Report 3 (origin='to': dopo take-on) e report 4 (origin='ca': dopo carry): stesso layout."""
    ctx = _build_ctx(player_id, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label,
                     min_minutes, accent)
    wing = _winger_table(ds, df_score)
    ctx.ds_player = ds.loc[ds["playerId"] == player_id].iloc[0]
    n90 = max(float(ctx.ds_player["minuti_totali"]) / MINUTES_UNIT, 1e-9)
    ctx.rates_90 = {f"{k}90_{o}": float(ctx.ds_player[f"{n}_{o}"]) / n90
                    for k, n in (("shots", "shots"), ("chances", "chance")) for o in ("to", "ca")}
    if "origin" in seq_events.columns:
        ev = seq_events[(seq_events["playerId"] == player_id) & (seq_events["origin"] == origin)]
    else:
        ev = seq_events.iloc[0:0]

    fig, gs = _new_figure(ctx, height_ratios=[1.55, 1.55, 1.2])
    ax_sc = fig.add_subplot(gs[0, :])
    ax_sh = fig.add_subplot(gs[1, 0]); ax_ch = fig.add_subplot(gs[1, 1])
    ax_t1 = fig.add_subplot(gs[2, 0]); ax_t2 = fig.add_subplot(gs[2, 1])

    _draw_header(ctx)
    _draw_seq_scatter(ctx, ax_sc, wing, origin)
    _draw_seq_shots(ctx, ax_sh, ev, origin)
    _draw_seq_chances(ctx, ax_ch, ev, origin)
    after = SEQ_CFG[origin]["after"]
    _draw_top10(ctx, ax_t1, wing, f"shots90_{origin}", f"SHOTS {after}", "per 90 min")
    _draw_top10(ctx, ax_t2, wing, f"chances90_{origin}", f"CHANCES {after}", "per 90 min")
    return _finalize(ctx, [ax_sc, ax_sh, ax_ch, ax_t1, ax_t2], out_path, dpi)


def print_archetypes(df_pct: pd.DataFrame, comps_arch: np.ndarray, members: bool = False):
    """
    Per ogni ruolo stampa i cluster (id, n giocatori) con le metriche che li DIFFERENZIANO di piu' dagli altri
    archetipi: media del percentile (tra pari ruolo) del cluster e scarto rispetto al resto del ruolo.
    Sotto ogni cluster: i 8 giocatori piu' vicini al centroide (tutti i giocatori con members=True).
    """
    feats = [c for c in df_pct.columns if c.startswith(("vol_", "joint_"))]
    for role in sorted(df_pct["role"].dropna().unique()):
        n_role = int((df_pct["role"] == role).sum())
        if n_role < 8:
            print(f"\n{'=' * 80}\nROLE: {role} | n={n_role} -> troppo pochi giocatori per gli archetipi")
            continue
        arch = compute_archetypes(df_pct, comps_arch, role)
        rp = role_percentiles(df_pct, role)
        ids = df_pct["playerId"].values[arch["pos"]]
        groups = [ids[arch["labels"] == c] for c in range(arch["k"])]
        nm = df_pct["name"].values[arch["pos"]]
        dist = np.linalg.norm(arch["X"][:, None, :] - arch["centroids"][None, :, :], axis=2)
        print(f"\n{'=' * 80}\nROLE: {role}  |  n={n_role}  |  k={arch['k']}\n{'=' * 80}")
        for c in range(arch["k"]):
            sel = np.where(arch["labels"] == c)[0]
            dm = distinctive_metrics(rp, groups, c, n=12)
            print(f"\nCluster {c}  (n={len(sel)})   [media percentile tra pari ruolo | scarto vs resto del ruolo | scarto vs miglior altro archetipo]")
            print("\n".join(f"{m:<38s}{r['avg']:.2f}  ({r['lift']:+.2f} | {r['gap']:+.2f})" for m, r in dm.iterrows()))
            near = sel[np.argsort(dist[sel, c])]
            shown = near if members else near[:8]
            print("Players" + ("" if members else " (closest to centroid)") + ": " + ", ".join(nm[i] for i in shown))


# ============================================================
# 5) MAIN
# ============================================================
def resolve_player(df_score: pd.DataFrame, ds: pd.DataFrame, query: str | None, pid: int | None) -> int:
    if pid is not None:
        if pid in set(df_score["playerId"]):
            return pid
        why_row = ds[ds["playerId"] == pid]
        if why_row.empty:
            sys.exit(f"playerId {pid} non presente nel dataset.")
        r = why_row.iloc[0]
        sys.exit(f"{r['name']} (id {pid}) non e' nel campione del report: "
                 + ("portiere" if r["position"] == "GK" else f"minuti insufficienti ({r['minuti_totali']})"))
    exact = df_score[df_score["name"] == query]
    if len(exact) == 1:
        return int(exact["playerId"].iloc[0])
    if len(exact) > 1:
        sys.exit(f"'{query}' corrisponde a piu' giocatori: usa --id. " + ", ".join(map(str, exact["playerId"])))
    ci = df_score[df_score["name"].str.casefold() == query.casefold()]
    if len(ci) == 1:
        return int(ci["playerId"].iloc[0])
    in_ds = ds[ds["name"] == query]
    if len(in_ds):
        r = in_ds.iloc[0]
        sys.exit(f"{query} e' nel dataset ma non nel campione del report: "
                 + ("portiere" if r["position"] == "GK" else f"minuti insufficienti ({r['minuti_totali']})"))
    close = difflib.get_close_matches(query, ds["name"].tolist(), n=5, cutoff=0.5)
    sys.exit(f"Giocatore '{query}' non trovato." + (f" Forse intendevi: {', '.join(close)}" if close else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("players", nargs="*", help="nome/i del giocatore (esattamente come nel dataset)")
    ap.add_argument("--id", type=int, action="append", default=[], help="playerId (ripetibile)")
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--touches", type=Path, default=TOUCHES)
    ap.add_argument("--sequence-events", type=Path, default=SEQ_EVENTS,
                    help="tiri/chance create dopo take-on / carry (output di build_dataset.py), per i report 3 e 4")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--dpi", type=int, default=DPI)
    ap.add_argument("--font", default=None, help="nome del font (es. Montserrat); default: primo disponibile")
    ap.add_argument("--font-dir", type=Path, default=None, help="cartella con file .ttf/.otf da registrare")
    ap.add_argument("--type", choices=["profile", "archetype", "takeon", "carry", "both", "all"], default="all",
                    help="profile = report 1, archetype = report 2 (PCA del ruolo + archetipi), takeon = report 3 "
                         "(take-on delle ali), carry = report 4 (carry delle ali), both = report 1+2, all = tutti e quattro (default)")
    ap.add_argument("--arch-per", choices=["touches", "minutes"], default="touches",
                    help="base delle metriche per PCA/cluster degli archetipi: touches = per 100 tocchi (default), "
                         "minutes = per 90 minuti")
    ap.add_argument("--list-archetypes", action="store_true",
                    help="stampa archetipi di ogni ruolo con le metriche piu' impattanti e termina")
    ap.add_argument("--members", action="store_true", help="con --list-archetypes: elenca anche i giocatori")
    ap.add_argument("--accent", default=None, help="colore principale (hex, es. '#e21a2c'); default: dal logo")
    args = ap.parse_args(argv)
    if not args.players and not args.id and not args.list_archetypes:
        ap.error("indica almeno un giocatore (nome o --id)")

    print("Font:", setup_font(args.font, args.font_dir)[0])
    ds = load_dataset(args.dataset)
    min_minutes = min_minutes_required(ds)
    df_score, df_pct = build_features(ds, per="minutes")      # metriche generali
    _, df_pct_sim = build_features(ds, per="touches")          # solo per la similarita'
    assert (df_pct["playerId"].values == df_pct_sim["playerId"].values).all()
    touches = pd.read_csv(args.touches)
    zones = touch_zone_matrix(touches, df_pct_sim["playerId"].values)
    comps, var, _ = fit_pca(df_pct_sim, zones)                 # similarita': per 100 tocchi + distribuzione tocchi
    df_arch = df_pct_sim if args.arch_per == "touches" else df_pct
    comps_arch, var_a, evr_arch = fit_pca(df_arch)             # archetipi: solo metriche (nessuna distribuzione dei tocchi)
    print(f"Campione: {len(df_pct)} giocatori | archetipi calcolati {'per 100 tocchi' if args.arch_per == 'touches' else 'per 90 minuti'}"
          f" (varianza PCA {var_a:.1%})")

    if args.list_archetypes:
        print_archetypes(df_arch, comps_arch, args.members)
        return
    update = UPDATE_LABEL or dt.datetime.fromtimestamp(args.dataset.stat().st_mtime).strftime("%d.%m.%Y")

    targets = [resolve_player(df_score, ds, q, None) for q in args.players] + [
        resolve_player(df_score, ds, None, i) for i in args.id
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seq_events = None
    for pid in targets:
        nm = df_score.loc[df_score["playerId"] == pid, "name"].iloc[0]
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in nm.replace(" ", "_"))
        if args.type in ("profile", "both", "all"):
            out = args.out_dir / f"player_report_{safe}_{pid}.png"
            make_report(pid, df_score, df_pct, df_pct_sim, comps, touches, len(df_pct), update, args.dpi, out,
                        accent=args.accent, min_minutes=min_minutes)
            print(f"-> {out}")
        for rtype, origin in (("takeon", "to"), ("carry", "ca")):
            if args.type not in (rtype, "all"):
                continue
            if seq_events is None:
                if not args.sequence_events.exists():
                    msg = (f"{args.sequence_events} non trovato: rigenera il dataset con l'ultimo build_dataset.py "
                           f"(crea sequence_events.csv.gz)")
                    if args.type == rtype:
                        raise SystemExit(msg)
                    print("  ! report take-on/carry saltati: " + msg, file=sys.stderr)
                    seq_events = False
                else:
                    seq_events = pd.read_csv(args.sequence_events)
            if seq_events is False:
                continue
            out = args.out_dir / f"player_report_{rtype}_{safe}_{pid}.png"
            make_report_sequence(origin, pid, df_score, df_pct, df_pct_sim, comps, ds, touches, seq_events, len(df_pct),
                                 update, args.dpi, out, accent=args.accent, min_minutes=min_minutes)
            print(f"-> {out}")
        if args.type in ("archetype", "both", "all"):
            out = args.out_dir / f"player_report_archetype_{safe}_{pid}.png"
            make_report_archetype(pid, df_score, df_pct, df_pct_sim, comps, comps_arch, evr_arch, touches, len(df_pct), update,
                                  args.dpi, out, accent=args.accent, min_minutes=min_minutes, df_arch=df_arch)
            print(f"-> {out}")


if __name__ == "__main__":
    main()
