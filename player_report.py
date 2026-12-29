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
  python player_report.py "Kvaratskhelia" --type scores       # report 3: tutti i 10 score con le sotto-metriche
  python player_report.py "Kvaratskhelia" --type takeon       # report 4: take-on delle ali (serve sequence_events.csv.gz)
  python player_report.py "Kvaratskhelia" --type carry        # report 5: carry delle ali
  python player_report.py "Roberto Fernandez" --type shots    # report 6: tiri di piede dentro l'area (serve shots.csv.gz)
  python player_report.py "Rodri" --type transfer             # report 7: fit come acquisto per l'Arsenal (--team "Chelsea" per altre squadre)
  python player_report.py "Rodri" --dpi 600 --out-dir report/

Come ragiona il report
----------------------
* Metriche generali (profilo, top metriche, strength zone): normalizzate per 90 minuti.
* Similarita' (PCA / giocatori simili): normalizzata per 100 tocchi.
* Entrano nel confronto solo i non-portieri con minuti > (media - 1 dev.std.) dei minuti.
* Ogni metrica diventa un percentile sul campione (METRIC_SCALE = "tscore"); i 10 "score" del profilo sono medie di percentili,
  a loro volta trasformate in percentili. Con METRIC_SCALE = "tscore" si passa ai T-score (50 + 10 x z, tra 0 e T_MAX).
* Report 1: valori per 90 minuti con le azioni difensive aggiustate per possesso (PAdj).
  Report 2 (e giocatori simili): PCA sui valori GREZZI per 100 tocchi, senza aggiustamento per possesso.
* "Peers" = giocatori con lo stesso ruolo (Centre Back, Full Back, Midfielder, ...).
* I giocatori simili si cercano con una PCA a 12 componenti sulle metriche (valori grezzi per 100 tocchi).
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
SHOTS_FILE = Path("shots.csv.gz")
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
    "crossfatti", "crosssbagliati", "crossop_ok", "crossop_bad", "crossop_assist", "throughball_successful", "throughball_unsuccessful",
    "keypass", "assist", "prog_totali", "prog_riusciti_total", "Progressive Carries", "Carries", "touches", "Carries in Box",
    "passaggi_in_area_riusciti", "passaggi_in_area_sbagliati",
    "passaggi_prog_ric", "passaggi_box_ric", "passaggi_ric", "passaggi_cross_ric",
    "shots", "shots_in", "goals",
    *[f"{c}_{z}" for z in SHOT_ZONES for c in ("shots", "shots_in", "goals")],
    "harlw_def", "harlost_def", "harlw_att", "harlost_att", "gdw_def", "gdl_def", "gdw_att", "gdl_att", "xT_pass", "xT_carry", "pass_blocked",
    "poss_lost_def", "poss_lost_att", "cross_keypass", "cross_assist",
    "pass_fwd_ok", "pass_fwd_bad", "pass_bwd_ok", "pass_bwd_bad",
    "switch_ok", "switch_bad", "pass_own_ok", "pass_own_bad", "pass_opp_ok", "pass_opp_bad", "pass_f3_ok", "pass_f3_bad", "Carries into Final Third", "error", "error_shot", "tackle_lost", "xG", "xA", "assist_all", "xA_cross", "xA_sp", "xA_open", "xG_ib", "xG_ob", "xG_hd", "xG_ft",
    *[f"chance_{z}{s}" for z in CHANCE_SOURCES for s in ("", "_ast")],
    *[f"{c}_{z}" for z in SHOT_SOURCES for c in ("shots", "shots_in", "goals")],
]

# Normalizzazione per possesso (PAdj) delle metriche difensive: chi gioca contro avversari che tengono molto la palla
# ha piu' occasioni di difendere. Conteggio x (0.5 / possesso avversario), limitato a [PADJ_MIN, PADJ_MAX].
# Le percentuali (rapporti fra due conteggi aggiustati) non cambiano. Metti PADJ_ENABLED = False per disattivarla.
PADJ_ENABLED = True   # vale solo per le metriche per 90 minuti (report 1); la PCA per 100 tocchi usa i valori grezzi

# Scala delle metriche vol_/joint_: "tscore" (50 + 10 x z, z limitato a +-T_CLIP) oppure "percentile" (rank 0-1)
METRIC_SCALE = "tscore"
T_MAX = 100.0                        # massimo del T-score (minimo = 100 - T_MAX): 100 -> scala 0-100, 90 -> scala 10-90
T_CLIP = (T_MAX - 50.0) / 10.0       # z limitato a +-T_CLIP (100 -> +-5, 90 -> +-4)
T_BAR_MIN, T_BAR_MAX = 100.0 - T_MAX, T_MAX   # nei grafici a barre: T_BAR_MIN = barra vuota, T_BAR_MAX = barra piena
PADJ_MIN, PADJ_MAX = 0.6, 1.6
BLOCK_TEXT_SCALE = 1.22   # report 3 (blocchi): ingrandimento del testo delle singole metriche e dei numeri (1 = come prima)
PADJ_COLS = [
    "Interception_Difence", "Interception_Attacking", "BallRecovery_Difence", "BallRecovery_Attacking",
    "Tackle_Difence", "Tackle_Attacking", "tackle_lost", "Clearance_Head", "Clearance_Foot", "SavedShot",
    "pass_blocked", "cross_blocked", "smotakl", "chlwch", "harlw_def", "harlost_def", "gdw_def", "gdl_def",
]

OPTIONAL_COLS = ["touches_box", "sca", "sca_to", "sca_ca", "sca_def", "sca_pass", "xT_pass_open", "xT_pass_prog", "keypass_op", "assist_op", "xA_op", "xg_blocked", "xt_clr_head", "xt_clr_foot"]   # solo nel dataset ricostruito
PADJ_OPTIONAL = ["xg_blocked", "xt_clr_head", "xt_clr_foot"]   # difensive: aggiustate per possesso se presenti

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
INVERTED: set = set()        # (score, etichetta) delle metriche "al contrario" (meno e' meglio): barra seguita da un "-"
INVERTED_LEAVES: set = set()  # le stesse, come colonne 'leaf_<nome>' (report 1)
ATT_ZONES = ("ib", "ob", "hd")   # zone di tiro dello score Attacking (niente tiri di piede in generale)
LEAF_SCORE: dict = {}   # 'leaf_<metrica>' -> score di appartenenza (riempito da build_features)
IN_POSSESSION_SCORES = ("score_passing", "score_progression", "score_carrying", "score_creation", "score_shooting")
OUT_POSSESSION_SCORES = ("score_box_defending", "score_deep_ballwinning", "score_high_turnovers", "score_duelling")
SCORE_COLS = [
    "score_box_defending", "score_deep_ballwinning", "score_high_turnovers", "score_duelling",
    "score_passing", "score_progression", "score_carrying", "score_creation",
    "score_shooting",
]
SCORE_LABELS = {
    "score_box_defending": "Defending",
    "score_deep_ballwinning": "Deep Control",
    "score_high_turnovers": "High Control",
    "score_duelling": "Duelling",
    "score_passing": "Passing",
    "score_progression": "Progression",
    "score_carrying": "Carrying",
    "score_creation": "Creation",
    "score_shooting": "Attacking",
}


def load_dataset(path: Path) -> pd.DataFrame:
    ds = pd.read_csv(path)
    ds["playerId"] = ds["playerId"].astype("int64")
    missing = [c for c in RATE_COLS if c not in ds.columns]
    if missing:
        raise SystemExit(f"Il dataset non ha le colonne {missing}: rigenera dataset_finale.csv con l'ultimo build_dataset.py")
    return ds


_TM_POSS_CACHE: dict = {}


def _team_poss_from_matches() -> "pd.Series | None":
    """Possesso medio stagionale per squadra (quota di passaggi) dalla colonna `poss` di team_matches.csv, se il file c'e'
    (cartella corrente o cartella dello script). None altrimenti."""
    if "v" in _TM_POSS_CACHE:
        return _TM_POSS_CACHE["v"]
    dirs = [Path("."), DATASET.parent]
    try:
        dirs.append(Path(__file__).resolve().parent)
    except NameError:       # notebook
        pass
    v = None
    for dr in dirs:
        f = dr / "team_matches.csv"
        if f.exists():
            try:
                tm = pd.read_csv(f, usecols=["teamId", "poss"])
                v = pd.to_numeric(tm["poss"], errors="coerce").groupby(tm["teamId"]).mean()
            except Exception:
                v = None
            break
    _TM_POSS_CACHE["v"] = v
    return v


def padj_factor(ds: pd.DataFrame) -> pd.Series:
    """Fattore PAdj per giocatore (indice = playerId): 0.5 / possesso medio dell'avversario nelle partite giocate.
    Ordine di preferenza: 1) colonna opp_poss del dataset (partita per partita, da build_dataset.py), a meno che si discosti
    troppo dal possesso di team_matches.csv; 2) possesso di team_matches.csv (1 - possesso della squadra); 3) stima dai tocchi."""
    tm_poss = _team_poss_from_matches()
    opp = None
    if "opp_poss" in ds.columns:
        cand = pd.to_numeric(ds["opp_poss"], errors="coerce")
        ok = True
        if tm_poss is not None:
            w = ds["minuti_totali"].fillna(0)
            own_ds = 1.0 - (cand.fillna(0.5) * w).groupby(ds["teamId"]).sum() / w.groupby(ds["teamId"]).sum().replace(0, np.nan)
            diff = (own_ds - tm_poss.reindex(own_ds.index)).abs().dropna()
            if len(diff) and diff.mean() > 0.05:
                ok = False
                print(f"  ! padj: opp_poss del dataset si discosta dal possesso di team_matches.csv (scarto medio {diff.mean() * 100:.1f} punti): uso team_matches.csv",
                      file=sys.stderr)
        if ok:
            opp = cand.fillna(0.5)
    if opp is None and tm_poss is not None:
        opp = (1.0 - ds["teamId"].map(tm_poss)).fillna(0.5)
    if opp is None:
        print("  ! padj: ne' opp_poss ne' team_matches.csv: possesso stimato dai tocchi (rigenera il dataset per il dato esatto)", file=sys.stderr)
        t = ds.groupby("teamId")["touches"].sum()
        lg = pd.Series({tid: (team_league(tid) or "?") for tid in t.index})
        own = t / (t + t.groupby(lg).transform("mean"))
        opp = (1.0 - ds["teamId"].map(own)).fillna(0.5)
    f = (0.5 / opp.clip(lower=0.25, upper=0.75)).clip(PADJ_MIN, PADJ_MAX)
    return pd.Series(f.to_numpy(), index=ds["playerId"].to_numpy())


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


_T_GROUPS = None     # se impostato (da build_features(by_role=True)): ruolo di ogni riga del campione, i T-score si calcolano per ruolo
T_BY_ROLE = False    # ultimo valore usato: serve solo per la nota a piede pagina dei report


def _tscore_series(x: pd.Series) -> pd.Series:
    """T-score = 50 + 10 z (z = (x - media) / dev.std. sul campione), z limitato a +-T_CLIP, cioe' T tra 100 - T_MAX e T_MAX.
    Con _T_GROUPS impostato media e dev.std. sono quelle del ruolo (il giocatore si confronta solo con i pari ruolo)."""
    x = x.replace([np.inf, -np.inf], np.nan)
    if _T_GROUPS is not None and len(x) == len(_T_GROUPS) and x.index.equals(_T_GROUPS.index):
        g = x.groupby(_T_GROUPS)
        sd = g.transform(lambda v: v.std(ddof=0))
        z = ((x - g.transform("mean")) / sd.where(sd > 0)).fillna(0.0)
        return 50.0 + 10.0 * z.clip(-T_CLIP, T_CLIP)
    sd = x.std(ddof=0)
    z = (x - x.mean()) / sd if sd > 0 else x * 0
    return 50.0 + 10.0 * z.clip(-T_CLIP, T_CLIP)


def build_features(ds: pd.DataFrame, per: str = "minutes", by_role: bool = False):
    """Come _build_features_impl; by_role=True calcola tutti i T-score (metriche e score) solo tra i giocatori dello stesso ruolo."""
    global _T_GROUPS, T_BY_ROLE
    _T_GROUPS = None
    if by_role:
        _s = select_sample(ds).reset_index(drop=True)
        _T_GROUPS = _s["position"].apply(get_role_label)
        _T_GROUPS.index = _s.index
    T_BY_ROLE = bool(by_role)
    try:
        return _build_features_impl(ds, per)
    finally:
        _T_GROUPS = None


def _build_features_impl(ds: pd.DataFrame, per: str = "minutes"):
    """
    Restituisce (df_score, df_pct):
      df_score -> 10 score per giocatore (per il radar): T-score (0-100, media 50) o percentili 0-100
      df_pct   -> metriche 'vol_*' e 'joint_*' come T-score (o percentili, vedi METRIC_SCALE)

    per = "minutes" -> conteggi per 90 minuti, azioni difensive aggiustate per possesso (metriche generali del report)
    per = "touches" -> conteggi per 100 tocchi GREZZI, senza aggiustamento per possesso (similarita' / PCA / archetipi)
    Il campione (e l'ordine delle righe di df_pct) e' identico nei due casi.
    """
    s = select_sample(ds).reset_index(drop=True)
    if per == "minutes":
        denom = s["minuti_totali"] / MINUTES_UNIT
    elif per == "touches":
        denom = s["touches"] / TOUCH_UNIT
    else:
        raise ValueError("per deve essere 'minutes' o 'touches'")
    cols = RATE_COLS + [c for c in OPTIONAL_COLS if c in s.columns]   # touches_box: dataset ricostruito
    r = s[cols].div(denom, axis=0).fillna(0)
    if PADJ_ENABLED and per == "minutes":
        pcols = [c for c in (*PADJ_COLS, *PADJ_OPTIONAL) if c in r.columns]
        r[pcols] = r[pcols].mul(s["playerId"].map(padj_factor(ds)).fillna(1.0).to_numpy(), axis=0)

    tscore = METRIC_SCALE == "tscore"
    top = 100.0 if tscore else 1.0   # massimo della scala: serve per invertire le metriche "meno e' meglio"

    def rk(x):
        """Valore della metrica sul campione: T-score (50 + 10 z, z in [-T_CLIP, T_CLIP]) o percentile 0-1."""
        return _tscore_series(x) if tscore else x.rank(pct=True)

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
    p["cross_vol"] = rk(r["crossop_ok"] + r["crossop_bad"])          # cross in gioco aperto
    p["cross_pct"] = rk(r["crossop_ok"] / (r["crossop_ok"] + r["crossop_bad"]))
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
    # xA e (assist - xA) per categoria: cross, gioco aperto (key pass senza cross), palle inattive
    for k_, xa_, as_ in (("c", "xA_cross", "crossop_assist"), ("o", "xA_open", "assist"), ("s", "xA_sp", "chance_sp_ast")):
        p[f"xa{k_}_vol"] = rk(r[xa_])
        p[f"xa{k_}_diff"] = rk(r[as_] - r[xa_])
    # xG e (gol - xG) per zona / parte del corpo del tiro
    for z in SHOT_ZONES:
        p[f"xg_vol_{z}"] = rk(r[f"xG_{z}"])
        p[f"xg_diff_{z}"] = rk(r[f"goals_{z}"] - r[f"xG_{z}"])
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
    p["cross_ast_vol"] = rk(r["crossop_assist"])
    p["cross_ast_pct"] = rk(r["cross_assist"] / r["cross_keypass"])
    # possesso perso per metà campo: percentile invertito (100 = perde meno palloni), cosi' "piu' alto = meglio"
    p["secure_def"] = top - rk(r["poss_lost_def"])
    p["secure_att"] = top - rk(r["poss_lost_att"])
    if "touches_box" in r.columns:
        p["touches_box"] = rk(r["touches_box"])
    for c in ("sca", "sca_to", "sca_ca", "sca_def", "sca_pass"):
        if c in r.columns:
            p[c] = rk(r[c])
    _sw = r["switch_ok"] + r["switch_bad"]
    p["sw_vol"] = rk(_sw)
    p["sw_pct"] = rk(r["switch_ok"] / _sw.replace(0, np.nan))
    for c in PADJ_OPTIONAL:
        if c in r.columns:
            p[c] = rk(r[c])
    p["xt_pass_open"] = rk(r["xT_pass_open"] if "xT_pass_open" in r.columns else r["xT_pass"])      # xT dei passaggi in gioco aperto
    p["xt_pass_prog"] = rk(r["xT_pass_prog"] if "xT_pass_prog" in r.columns else r["xT_pass"])      # xT dei passaggi progressivi
    for z in ATT_ZONES:   # xG per tiro (0 tiri = neutro)
        p[f"xgps_{z}"] = rk(r[f"xG_{z}"] / r[f"shots_{z}"].replace(0, np.nan))
    p["tb_vol"] = rk(r["throughball_successful"] + r["throughball_unsuccessful"])
    p["tb_pct"] = rk(r["throughball_successful"] / (r["throughball_successful"] + r["throughball_unsuccessful"]))
    # chance create in gioco aperto COMPRESI i cross su azione (esclusi solo calci piazzati): key pass, assist, xA
    # (se il dataset e' vecchio e non ha keypass_op/assist_op/xA_op: key pass/assist/xA di gioco aperto + quelli da cross)
    kp_op = r["keypass_op"] if "keypass_op" in r.columns else r["keypass"] + r["cross_keypass"]
    as_op = r["assist_op"] if "assist_op" in r.columns else r["assist"] + r["crossop_assist"]
    xa_op = r["xA_op"] if "xA_op" in r.columns else r["xA_open"] + r["xA_cross"]
    p["kpo_vol"], p["aso_vol"] = rk(kp_op), rk(as_op)
    p["xaop_vol"], p["xaop_diff"] = rk(xa_op), rk(as_op - xa_op)
    p["kpass_vol"] = rk(r["keypass"])
    p["kpass_pct"] = rk(r["assist"] / r["keypass"])
    p["assist_vol"] = rk(r["assist"])   # assist p90 (key pass -> gol): usato nello score Creation al posto della %
    for z in CHANCE_SOURCES:
        p[f"chance_{z}_ast_vol"] = rk(r[f"chance_{z}_ast"])
    p["err_shot_vol"] = rk(r["error_shot"])   # errori che portano a un tiro avversario, p90
    for z in (*SHOT_ZONES, *SHOT_SOURCES):
        p[f"goals_vol_{z}"] = rk(r[f"goals_{z}"])

    p["prog_vol"] = rk(r["prog_totali"])
    p["prog_pct"] = rk(r["prog_riusciti_total"] / r["prog_totali"])
    p["prog_carries"] = rk(r["Progressive Carries"])
    p["carries_vol"] = rk(r["Carries"])
    p["prog_carries_pct"] = rk(r["Progressive Carries"] / r["Carries"].replace(0, np.nan))  # quota di carry che vanno avanti
    # precisione complessiva nel passaggio (corti + medi + lunghi)
    _ok = sum(r[f"Passaggi {k} riusciti"] for k in ("corti", "medi", "lunghi"))
    _ko = sum(r[f"Passaggi {k} sbagliati"] for k in ("corti", "medi", "lunghi"))
    p["pass_acc"] = rk(_ok / (_ok + _ko).replace(0, np.nan))

    # duelli aerei separati per zona: volume e % di successo nella stessa zona
    for z, zk in (("def", "Dif"), ("att", "Att")):
        w, l_ = r[f"harlw_{z}"], r[f"harlost_{z}"]
        p[f"aerial_{z}_vol"] = rk(w + l_)
        p[f"aerial_{z}_pct"] = rk(w / (w + l_))
        # duelli a terra per zona (take-on riusciti + contrasti su dribbling + falli subiti vs persi): volume e %
        gw, gl = r[f"gdw_{z}"], r[f"gdl_{z}"]
        p[f"ground_{z}_vol"] = rk(gw + gl)
        p[f"ground_{z}_pct"] = rk(gw / (gw + gl))
    p["fouls_won"] = rk(r["foul"])
    p["fouls_committed"] = rk(r["foulfat"])   # nel report invertito (meno falli = meglio)
    p["xt_pass"] = rk(r["xT_pass"])
    p["xt_carry"] = rk(r["xT_carry"])

    box_tot = r["passaggi_in_area_riusciti"] + r["passaggi_in_area_sbagliati"]
    p["box_vol"] = rk(box_tot)
    p["box_pct"] = rk(r["passaggi_in_area_riusciti"] / box_tot)
    p["carries_box"] = rk(r["Carries in Box"])
    p["carries_f3"] = rk(r["Carries into Final Third"])
    for k in ("own", "opp", "f3"):
        _t = r[f"pass_{k}_ok"] + r[f"pass_{k}_bad"]
        p[f"{k}_vol"] = rk(_t)
        p[f"{k}_pct"] = rk(r[f"pass_{k}_ok"] / _t.replace(0, np.nan))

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
    p["rec_cross"] = rk(r["passaggi_cross_ric"])

    # metriche indefinite (rapporti 0/0): percentili = 0 (come nel notebook); T-score = 50 (neutro, nessuna informazione)
    P = pd.DataFrame(p).fillna(50.0 if tscore else 0)
    avg2 = lambda a, b: P[a] * 0.5 + P[b] * 0.5  # noqa: E731
    # metrica aggregata per zona/parte del corpo (4 in tutto): media di
    # (tiri + % in porta), (tiri in porta + % gol), tutte riferite a quella zona
    cross_agg = (  # cross (vol + %) + cross key pass (vol + %) + cross assist (vol + %)
        avg2("cross_vol", "cross_pct") + avg2("cross_kp_vol", "cross_kp_pct") + avg2("cross_ast_vol", "cross_ast_pct")
    ) / 3
    # versioni "arricchite" per gli score (se mancano le colonne nuove del dataset restano le metriche singole)
    clr_head_agg = avg2("clearances_head", "xt_clr_head") if "xt_clr_head" in P.columns else P.clearances_head
    clr_foot_agg = avg2("clearances_foot", "xt_clr_foot") if "xt_clr_foot" in P.columns else P.clearances_foot
    blk_agg = avg2("shots_blocked", "xg_blocked") if "xg_blocked" in P.columns else P.shots_blocked
    take_agg = avg2("takeons", "takeons_pct")                                              # duelli: volume + % di successo
    sca_cols = [c for c in ("sca_pass", "sca_to", "sca_ca", "sca_def") if c in P.columns] or [c for c in ("sca",) if c in P.columns]   # solo le 3 specifiche (dataset vecchio: totale)
    pos_agg = (P.rec_cross + P.rec_prog + P.rec_box) / 3                                   # posizionamento offensivo
    sca_agg = sum(P[c] for c in sca_cols) / len(sca_cols) if sca_cols else None
    carry_agg = P.carries_vol
    cross_agg2 = (P.cross_vol + P.cross_pct + P.cross_ast_vol) / 3                          # volume, accuracy, assist
    shot_agg = {
        z: (avg2(f"shots_vol_{z}", f"shots_target_pct_{z}") + avg2(f"shots_in_vol_{z}", f"target_goal_pct_{z}")) / 2
        for z in (*SHOT_ZONES, *SHOT_SOURCES)
    }
    err_agg = avg2("err_vol", "err_shot_pct")       # (resta per le metriche 'joint_' dell'explorer)
    err_agg2 = avg2("err_vol", "err_shot_vol")      # errori + errori verso un tiro, entrambi p90
    won_deep = (P.Interception_Difence + P.BallRecovery_Difence + P.Tackle_Difence) / 3
    won_high = (P.Interception_Attacking + P.BallRecovery_Attacking + P.Tackle_Attacking) / 3
    lost_deep = (P.secure_def + (top - P.err_shot_vol)) / 2   # palle perse + errori che portano a un tiro (invertiti)
    # aggregato di zona per lo score Shooting: tiri (volume) + % tiri in porta + gol p90
    shot_agg2 = {z: (P[f"shots_vol_{z}"] + P[f"shots_in_vol_{z}"] + P[f"shots_target_pct_{z}"] + P[f"goals_vol_{z}"] + P[f"xg_vol_{z}"]
                     + P[f"xg_diff_{z}"] + P[f"xgps_{z}"]) / 7 for z in ATT_ZONES}
    cross_agg3 = (P.cross_vol + P.cross_pct) / 2                                             # cross: solo volume e accuracy
    open_agg = (P.kpo_vol + P.aso_vol + P.xaop_vol + P.xaop_diff) / 4                         # gioco aperto, cross inclusi
    sp_agg = (P.chance_sp_vol + P.chance_sp_ast_vol) / 2
    tb_agg = avg2("tb_vol", "tb_pct")

    # ---------------- 10 score (media delle metriche -> T-score, o percentile 0-100 con METRIC_SCALE = "tscore") ----
    sca_l = [P.sca] if "sca" in P.columns else []   # shot-creating actions (serve il dataset ricostruito)
    raw = {
        # ogni metrica compare in UN SOLO score
        "score_box_defending": (
            clr_head_agg + clr_foot_agg + blk_agg + P.pass_blocked + P.cross_blocked
        ) / 5,
        # Possession won (recuperi) + Possession lost (palle perse; in Deep anche gli errori, invertiti: meno errori = meglio)
        "score_deep_ballwinning": (won_deep + lost_deep) / 2,
        "score_high_turnovers": (won_high + P.secure_att) / 2,
        # bilancio falli, contrasti su dribbling, aerei e duelli a terra per zona, % tackle vinti
        "score_duelling": (
            P.foul_balance + take_agg + avg2("smotakl", "smotakl_pct")
            + avg2("aerial_def_vol", "aerial_def_pct") + avg2("aerial_att_vol", "aerial_att_pct")
            + avg2("ground_def_vol", "ground_def_pct") + avg2("ground_att_vol", "ground_att_pct")
        ) / 7,
        "score_passing": (
            avg2("short_vol", "short_pct") + avg2("medium_vol", "medium_pct")
            + avg2("long_vol", "long_pct") + avg2("own_vol", "own_pct") + avg2("opp_vol", "opp_pct")
            + P.rec_all + P.xt_pass_open
        ) / 7,
        # possessi persi nella metà difensiva e offensiva + errori (tutto invertito: piu' alto = meglio)
        # passaggi progressivi e in area (vol + %), ricevuti in progressione / in area, xT dei passaggi, tocchi in area
        "score_progression": (
            avg2("prog_vol", "prog_pct") + avg2("f3_vol", "f3_pct") + avg2("box_vol", "box_pct") + P.xt_pass_prog
        ) / 4,
        "score_carrying": (carry_agg + P.prog_carries + P.carries_f3 + P.carries_box + P.xt_carry) / 5,
        "score_creation": (
            cross_agg3 + open_agg + sp_agg + tb_agg + (sca_agg if sca_agg is not None else 0)
        ) / (4 + (1 if sca_agg is not None else 0)),
        # 4 zone/parte del corpo (dentro/fuori area, testa, piede), ciascuna con xG e gol - xG, + posizionamento offensivo
        "score_shooting": (sum(shot_agg2.values()) + pos_agg) / (len(shot_agg2) + 1),
    }
    ids = ["playerId", "name", "teamId", "position", "minuti_totali"] + [
        c for c in ("starts", "sub_apps", "age", "nationality") if c in s.columns]
    df_score = s[ids].copy()
    for col in SCORE_COLS:
        df_score[col] = _tscore_series(raw[col]) if tscore else raw[col].rank(pct=True) * 100

    # ---- metriche aggregate di ogni score + componenti: T-score + valore grezzo (p90, % oppure p90 con PAdj) ----
    def ratio(a_, b_):
        return a_ / b_.replace(0, np.nan) * 100   # NaN se 0/0 (nel report diventa 0, negli archetipi la media del campione)
    cross_tot_ = r["crossop_ok"] + r["crossop_bad"]
    INVERTED.clear(); INVERTED_LEAVES.clear()
    def inv(sc, *labels):
        INVERTED.update((sc, l_) for l_ in labels)
    SC = {}   # score -> [(livello "a"/"c", etichetta, T, grezzo, tipo)]   tipo: "n" p90, "p" p90 con PAdj, "%" percentuale, "" nessuno
    def A(sc, label, t, rv=None, kind=""):
        SC.setdefault(sc, []).append(("a", label, t, rv, kind))
    def C(sc, label, t, rv=None, kind=""):
        SC.setdefault(sc, []).append(("c", label, t, rv, kind))
    def A2(sc, label, vol_k, pct_k, vol_raw, pct_raw, n1="Volume", n2="Success %", padj=False):
        A(sc, label, avg2(vol_k, pct_k)); C(sc, n1, P[vol_k], vol_raw, "p" if padj else "n"); C(sc, n2, P[pct_k], pct_raw, "%")
    sc = "score_box_defending"
    for lab, k, col, xk, agg in (("Clearances - head", "clearances_head", "Clearance_Head", "xt_clr_head", clr_head_agg),
                                 ("Clearances - foot", "clearances_foot", "Clearance_Foot", "xt_clr_foot", clr_foot_agg)):
        if xk in P.columns:
            A(sc, lab, agg); C(sc, "Volume", P[k], r[col], "p"); C(sc, "xT of clearance zone", P[xk], r[xk], "p")
        else:
            A(sc, lab, P[k], r[col], "p")
    if "xg_blocked" in P.columns:
        A(sc, "Shots blocked", blk_agg); C(sc, "Volume", P.shots_blocked, r["SavedShot"], "p"); C(sc, "xG prevented", P.xg_blocked, r["xg_blocked"], "p")
    else:
        A(sc, "Shots blocked", P.shots_blocked, r["SavedShot"], "p")
    A(sc, "Passes blocked", P.pass_blocked, r["pass_blocked"], "p")
    A(sc, "Crosses blocked", P.cross_blocked, r["cross_blocked"], "p")
    for sc_, won_, lost_, zone_, keys_ in (
            ("score_deep_ballwinning", won_deep, lost_deep, "own half",
             (("Interceptions", "Interception_Difence"), ("Ball recoveries", "BallRecovery_Difence"), ("Tackles won", "Tackle_Difence"))),
            ("score_high_turnovers", won_high, None, "opp. half",
             (("Interceptions", "Interception_Attacking"), ("Ball recoveries", "BallRecovery_Attacking"), ("Tackles won", "Tackle_Attacking")))):
        A(sc_, f"Possession won - {zone_}", won_)
        for lab, k in keys_:
            C(sc_, lab, P[k], r[k], "p")
        if lost_ is not None:   # Deep: palle perse + errori che portano a un tiro (entrambi "al contrario": meno e' meglio)
            A(sc_, f"Possession lost - {zone_}", lost_)
            C(sc_, "Possessions lost", P.secure_def, r["poss_lost_def"], "n")
            C(sc_, "Errors leading to shot", top - P.err_shot_vol, r["error_shot"], "n")
            inv(sc_, f"Possession lost - {zone_}", "Possessions lost", "Errors leading to shot")
        else:
            A(sc_, f"Possession lost - {zone_}", P.secure_att, r["poss_lost_att"], "n")
            inv(sc_, f"Possession lost - {zone_}")
    sc = "score_duelling"
    A(sc, "Fouls balance", P.foul_balance, r["foul"] - r["foulfat"], "n")
    C(sc, "Fouls won", P.fouls_won, r["foul"], "n"); C(sc, "Fouls committed", top - P.fouls_committed, r["foulfat"], "n")
    inv(sc, "Fouls committed")
    A2(sc, "Take-ons", "takeons", "takeons_pct", r["tonss"] + r["tons"], ratio(r["tons"], r["tonss"] + r["tons"]))
    A2(sc, "1v1 defending", "smotakl", "smotakl_pct", r["smotakl"], ratio(r["smotakl"], r["smotakl"] + r["chlwch"]), padj=True)
    for z, nm in (("def", "own half"), ("att", "opp. half")):
        A2(sc, f"Aerial duels - {nm}", f"aerial_{z}_vol", f"aerial_{z}_pct", r[f"harlw_{z}"] + r[f"harlost_{z}"],
           ratio(r[f"harlw_{z}"], r[f"harlw_{z}"] + r[f"harlost_{z}"]), padj=(z == "def"))
    for z, nm in (("def", "own half"), ("att", "opp. half")):
        A2(sc, f"Ground duels - {nm}", f"ground_{z}_vol", f"ground_{z}_pct", r[f"gdw_{z}"] + r[f"gdl_{z}"],
           ratio(r[f"gdw_{z}"], r[f"gdw_{z}"] + r[f"gdl_{z}"]), padj=(z == "def"))
    sc = "score_passing"
    for lab, k, key in (("Short passes", "short", "corti"), ("Medium passes", "medium", "medi"), ("Long passes", "long", "lunghi")):
        ok, ko = r[f"Passaggi {key} riusciti"], r[f"Passaggi {key} sbagliati"]
        A2(sc, lab, f"{k}_vol", f"{k}_pct", ok + ko, ratio(ok, ok + ko), "Volume", "Accuracy %")
    for k, lab in (("own", "Passes - own half"), ("opp", "Passes - opp. half")):
        tot = r[f"pass_{k}_ok"] + r[f"pass_{k}_bad"]
        A2(sc, lab, f"{k}_vol", f"{k}_pct", tot, ratio(r[f"pass_{k}_ok"], tot), "Volume", "Accuracy %")
    A(sc, "Passes received", P.rec_all, r["passaggi_ric"], "n")
    A(sc, "Pass xT", P.xt_pass_open, r["xT_pass_open"] if "xT_pass_open" in r.columns else r["xT_pass"], "n")
    sc = "score_progression"
    A2(sc, "Progressive passes", "prog_vol", "prog_pct", r["prog_totali"], ratio(r["prog_riusciti_total"], r["prog_totali"]), "Volume", "Accuracy %")
    tot = r["pass_f3_ok"] + r["pass_f3_bad"]
    A2(sc, "Passes into final third", "f3_vol", "f3_pct", tot, ratio(r["pass_f3_ok"], tot), "Volume", "Accuracy %")
    A2(sc, "Passes into box", "box_vol", "box_pct", box_tot, ratio(r["passaggi_in_area_riusciti"], box_tot), "Volume", "Accuracy %")
    A(sc, "Progressive pass xT", P.xt_pass_prog, r["xT_pass_prog"] if "xT_pass_prog" in r.columns else r["xT_pass"], "n")
    sc = "score_carrying"
    A(sc, "Carries", P.carries_vol, r["Carries"], "n")
    A(sc, "Progressive carries", P.prog_carries, r["Progressive Carries"], "n")
    A(sc, "Carries into final third", P.carries_f3, r["Carries into Final Third"], "n")
    A(sc, "Carries into box", P.carries_box, r["Carries in Box"], "n")
    A(sc, "Carry xT", P.xt_carry, r["xT_carry"], "n")
    sc = "score_creation"
    A(sc, "Crosses - open play", cross_agg3)
    C(sc, "Volume", P.cross_vol, cross_tot_, "n"); C(sc, "Accuracy %", P.cross_pct, ratio(r["crossop_ok"], cross_tot_), "%")
    A(sc, "Chances created - open play", open_agg)
    C(sc, "Key passes", P.kpo_vol, kp_op, "n"); C(sc, "Assists", P.aso_vol, as_op, "n")
    C(sc, "xA", P.xaop_vol, xa_op, "n"); C(sc, "Assists - xA", P.xaop_diff, as_op - xa_op, "n")
    A(sc, "Chances created - set-pieces", sp_agg)
    C(sc, "Key passes", P.chance_sp_vol, r["chance_sp"], "n"); C(sc, "Assists", P.chance_sp_ast_vol, r["chance_sp_ast"], "n")
    A2(sc, "Through balls", "tb_vol", "tb_pct", r["throughball_successful"] + r["throughball_unsuccessful"],
       ratio(r["throughball_successful"], r["throughball_successful"] + r["throughball_unsuccessful"]), "Volume", "Accuracy %")
    if sca_agg is not None:
        if sca_cols == ["sca"]:
            A(sc, "Shot-creating actions", P.sca, r["sca"], "n")
        else:
            A(sc, "Shot-creating actions", sca_agg)
            for c_, lab_ in (("sca_pass", "SCA from pass"), ("sca_to", "SCA from take-on"), ("sca_ca", "SCA from carry"), ("sca_def", "SCA from defensive action")):
                if c_ in P.columns:
                    C(sc, lab_, P[c_], r[c_], "n")
    sc = "score_shooting"
    zl = {"ib": "inside box", "ob": "outside box", "hd": "headers"}
    for z in ATT_ZONES:
        A(sc, f"Shots - {zl[z]}", shot_agg2[z])
        C(sc, "Shots", P[f"shots_vol_{z}"], r[f"shots_{z}"], "n")
        C(sc, "Shots on target", P[f"shots_in_vol_{z}"], r[f"shots_in_{z}"], "n")
        C(sc, "Shots on target %", P[f"shots_target_pct_{z}"], ratio(r[f"shots_in_{z}"], r[f"shots_{z}"]), "%")
        C(sc, "Goals", P[f"goals_vol_{z}"], r[f"goals_{z}"], "n")
        C(sc, "xG", P[f"xg_vol_{z}"], r[f"xG_{z}"], "n")
        C(sc, "xG per shot", P[f"xgps_{z}"], (r[f"xG_{z}"] / r[f"shots_{z}"].replace(0, np.nan)), "n")
        C(sc, "Goals - xG", P[f"xg_diff_{z}"], r[f"goals_{z}"] - r[f"xG_{z}"], "n")
    A(sc, "Offensive positioning", pos_agg)
    C(sc, "Crosses received", P.rec_cross, r["passaggi_cross_ric"], "n")
    C(sc, "Progressive passes received", P.rec_prog, r["passaggi_prog_ric"], "n")
    C(sc, "Passes received into box", P.rec_box, r["passaggi_box_ric"], "n")
    # ---- metriche "foglia" (singole sotto-stats, valore grezzo) per gli archetipi: colonne raw100_* quando per = "touches" ----
    leaf = {}
    leaf_t, leaf_sc = {}, {}   # T-score (alto = meglio) di ogni singola sotto-metrica e score di appartenenza: servono al report 1
    for sc_, items in SC.items():
        parent = ""
        for lv, lab, t, rv, kind in items:
            if lv == "a":
                parent = lab
            if rv is None or not kind:
                continue
            name = lab if (lv == "a" or lab.startswith(parent)) else f"{parent} - {lab}"
            if name in leaf:
                name = f"{SCORE_LABELS[sc_]}: {name}"
            leaf[name] = rv
            leaf_t[name] = (_tscore_series(t) if tscore else t).fillna(50.0 if tscore else 0.5)
            leaf_sc[name] = sc_
            if (sc_, lab) in INVERTED:
                INVERTED_LEAVES.add("leaf_" + name)
    LEAF_SCORE.clear(); LEAF_SCORE.update({"leaf_" + k: v for k, v in leaf_sc.items()})
    cmp_cols = {}
    for sc_, items in SC.items():
        for i, (lv, lab, t, rv, kind) in enumerate(items):
            tt = _tscore_series(t) if tscore else t   # ogni valore mostrato e' un vero T-score (media 50, dev.std. 10 sul campione)
            cmp_cols[f"cmp|{sc_}|{i:02d}|{lv}|{lab}"] = tt.to_numpy()
            if rv is not None and kind:
                cmp_cols[f"raw|{sc_}|{i:02d}|{lv}|{lab}|{kind}"] = rv.fillna(0).to_numpy()
    df_score = pd.concat([df_score, pd.DataFrame(cmp_cols, index=df_score.index)], axis=1)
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
        "joint_Errors_Leading_to_Shot": top - err_agg,  # errori (volume + % verso tiro), scala invertita: alto = meno errori
        "vol_Ball_Security_Dif._Half": P.secure_def,  # = scala invertita del possesso perso
        "vol_Ball_Security_Att._Half": P.secure_att,
    }
    for k, v in {**joints, **vols}.items():
        df_pct[k] = v
    # singole sotto-metriche del report 3 come T-score (colonne 'leaf_*'): usate dalle classifiche del report 1
    df_pct = pd.concat([df_pct, pd.DataFrame({"leaf_" + k: v.astype(float).to_numpy() for k, v in leaf_t.items()}, index=df_pct.index)], axis=1)
    if per == "touches":
        df_pct = pd.concat([df_pct, pd.DataFrame({"raw100_" + k: v.astype(float).to_numpy() for k, v in leaf.items()}, index=df_pct.index)], axis=1)
    df_pct["role"] = df_pct["position"].apply(get_role_label)
    return df_score, df_pct


def build_arch_features(df_pct_sim: pd.DataFrame) -> pd.DataFrame:
    """Matrice degli ARCHETIPI: TUTTE le singole sotto-statistiche (componenti degli score) come valori GREZZI per 100 tocchi
    (nessun T-score/percentile, nessun PAdj). Le colonne si chiamano 'vol_<nome>' cosi' le funzioni degli archetipi restano valide.
    Rapporti non definiti (0/0) = media del campione."""
    raw = [c for c in df_pct_sim.columns if c.startswith("raw100_")]
    if not raw:
        raise SystemExit("df_pct_sim senza colonne raw100_*: usa build_features(ds, per='touches')")
    base = [c for c in df_pct_sim.columns if not c.startswith(("vol_", "joint_", "raw100_", "leaf_"))]
    out = df_pct_sim[base].copy()
    for c in raw:
        v = df_pct_sim[c].astype(float)
        out["vol_" + c[len("raw100_"):]] = v.fillna(v.mean()).fillna(0)
    return out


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
ZONE_WEIGHT = 5.0        # peso complessivo del blocco zone, in "numero equivalente di feature" (1 feature = 1)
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


def fit_pca(df_pct: pd.DataFrame, zones: np.ndarray | None = None, clip: float | None = None):
    """PCA sulle feature percentili. Se `zones` e' dato (distribuzione dei tocchi), si aggiunge come blocco
    standardizzato con peso ZONE_WEIGHT (variabile 'nascosta': non compare in nessun elenco)."""
    feats = [c for c in df_pct.columns if c.startswith(("vol_", "joint_"))]
    X = StandardScaler().fit_transform(df_pct[feats].fillna(0))
    if clip:
        X = np.clip(X, -clip, clip)   # z limitato (come i T-score): i valori grezzi estremi/% su pochi campioni non dominano la PCA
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
    out = cand.head(top_n)[["playerId", "name", "position", "teamId", "distance", "similarity_score"]].reset_index(drop=True)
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
    for pre in ("vol_", "joint_", "leaf_"):
        if col.startswith(pre):
            col = col[len(pre):]
    return col.replace("_", " ").title() if "_" in col else col   # nomi degli archetipi (gia' leggibili) restano come sono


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


def _bar_scale(v):
    """Valore di una metrica -> riempimento della barra (0-100): T-score da T_BAR_MIN a T_BAR_MAX, oppure percentile 0-1."""
    v = np.asarray(v, dtype=float)
    if METRIC_SCALE == "tscore":
        return np.clip((v - T_BAR_MIN) / (T_BAR_MAX - T_BAR_MIN), 0, 1) * 100
    return v * 100


def _shown_scale(v):
    """Valore di una metrica come numero mostrato nei grafici (T-score, oppure percentile 0-100)."""
    return np.asarray(v, dtype=float) if METRIC_SCALE == "tscore" else np.asarray(v, dtype=float) * 100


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


def _new_figure(ctx, height_ratios=None, fig_h=None):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({
        "font.family": FONT_FAMILIES, "text.color": TEXT, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": LINE,
    })
    H = fig_h or FIG_H
    ctx.H = H
    ctx.head_y0 = 1 - (0.19 + 0.05 + 1.0) / H               # testata: 1.0 pollice
    ctx.fig = plt.figure(figsize=(FIG_W, H), facecolor=BG)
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


def _same_color(c1, c2, tol=0.12) -> bool:
    from matplotlib.colors import to_rgb
    return float(np.abs(np.array(to_rgb(c1)) - np.array(to_rgb(c2))).max()) < tol


def _radar_title(ax, title, logo=None, color="#2b2b2b", team=""):
    """Titolo del radar: quadratino col colore del giocatore + stemma + nome e similarity; sotto la squadra in grigio."""
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    kw = dict(xycoords="axes fraction", textcoords="offset points", annotation_clip=False)
    ax.annotate("■", xy=(0.0, 1.075), xytext=(0, 0), ha="left", va="center", fontsize=8, color=color, **kw)
    x_text = 13
    if logo is not None:
        ax.add_artist(AnnotationBbox(OffsetImage(logo, zoom=LOGO_SIMILAR_PT / max(logo.shape[0], 1)), (0.0, 1.075), frameon=False,
                                     pad=0.0, box_alignment=(0, 0.5), xycoords="axes fraction", xybox=(x_text, 0),
                                     boxcoords="offset points"))
        x_text += LOGO_SIMILAR_PT + 4
    ax.annotate(title, xy=(0.0, 1.075), xytext=(x_text, 3), ha="left", va="center", fontsize=7.4, fontweight="bold", color=TEXT, **kw)
    if team:
        ax.annotate(team, xy=(0.0, 1.075), xytext=(x_text, -6), ha="left", va="center", fontsize=6, color=MUTED, **kw)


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
    rows: [{label, value (riempimento barra 0-100), shown (numero mostrato, default = value), right (testo),
            marker (posizione 0-100 opzionale)}]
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
        if r.get("inv"):   # metrica "al contrario" (meno e' meglio): segno meno dopo la barra
            ax.text(9.5, y, "−", va="center", ha="left", fontsize=7.5, color=TEXT, fontweight="bold")
        ax.text(9.65, y, f'{r.get("shown", r["value"]):.0f}', va="center", ha="left", fontsize=8.5, color=TEXT, fontweight="bold")


def _draw_strength_zone(ctx, ax):
    from matplotlib.patches import Rectangle

    rank_series = ctx.rank_series
    x_col, y_col = rank_series.nlargest(2).index[:2]
    px = _shown_scale(ctx.peers_pct[x_col].astype(float).values)
    py = _shown_scale(ctx.peers_pct[y_col].astype(float).values)
    pl = (float(_shown_scale(ctx.row_pct[x_col])), float(_shown_scale(ctx.row_pct[y_col])))
    _clean_ax(ax)
    _panel_title(ctx, ax, "STRENGTH ZONE")
    if METRIC_SCALE == "tscore":   # T-score: assi attorno a 50, estesi ai valori osservati
        lo = min(T_BAR_MIN - 3, px.min() - 2, py.min() - 2, pl[0] - 2, pl[1] - 2)
        hi = max(T_BAR_MAX + 3, px.max() + 2, py.max() + 2, pl[0] + 2, pl[1] + 2)
    else:
        lo, hi = -3, 103
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    mx_, my_ = np.mean(px), np.mean(py)
    ax.add_patch(Rectangle((mx_, my_), hi - mx_, hi - my_, color=ctx.accent_soft, lw=0, zorder=0))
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
             f"Whoscored.com  |  Top5 Leagues {SEASON}  -  UPDATE: {ctx.update_label}  |  "
             f"Per {MINUTES_UNIT} min, defensive actions possession adj.  |  Similarity & archetypes: raw per {TOUCH_UNIT} touches"
             f"{('  |  T-scores' + (' vs same-role peers' if T_BY_ROLE else '')) if METRIC_SCALE == 'tscore' else ''}  |  {HANDLE}",
             ha="center", va="bottom", fontsize=6.3, color="#7a7a7a")
    fig.add_artist(Rectangle((0, 0), 1, 0.05 / H, transform=fig.transFigure, color=ctx.accent, lw=0))
    fig.savefig(out_path, dpi=dpi, facecolor="white", edgecolor="none", bbox_inches="tight")
    plt.close(fig)
    return out_path


def _prepare_peer_ranks(ctx):
    pct_cols = [c for c in ctx.df_pct.columns if c.startswith("leaf_")]   # singole sotto-metriche del report 3
    # un aggregato con componenti (es. 'Fouls balance') non e' una singola metrica: restano le sue componenti
    pct_cols = [c for c in pct_cols if not any(o_.startswith(c + " - ") for o_ in pct_cols)]
    ranks, pos = {}, {}
    for col in pct_cols:
        vals, v = ctx.peers_pct[col].astype(float), float(ctx.row_pct[col])
        ranks[col] = (vals < v).mean()
        pos[col] = int((vals > v).sum() + 1)
    ctx.rank_series, ctx.peer_rank_pos = pd.Series(ranks), pos


# ------------------------------------------------------------------
# REPORT 1: profilo
# ------------------------------------------------------------------
def _draw_radar(ctx, ax, params, vals, peer_vals, label_fs=8, num_fs=7.5, scale=None, compare_color=None, show_nums=True,
                hollow=False, highs=None, extra=None):
    """Radar mplsoccer: niente scala 0-100 e niente valori numerici, solo i nomi delle metriche."""
    from matplotlib.colors import to_rgba
    from mplsoccer import Radar

    n = len(params)
    low, high = [0] * n, ([float(h) for h in highs] if highs is not None else [100] * n)   # highs: massimo di ogni asse
    radar = Radar(params, low, high, lower_is_better=[], round_int=[False] * n, num_rings=5,
                  ring_width=1, center_circle_radius=0.3)
    radar2 = Radar(params, low, high, lower_is_better=[], round_int=[False] * n, num_rings=5,
                   ring_width=0.9, center_circle_radius=0.3)
    radar.setup_axis(ax=ax)
    ax.set_facecolor(BG)
    radar.draw_circles(ax=ax, facecolor="white", edgecolor=BAR_BG, linestyle="-")
    radar.spoke(ax=ax, color=BAR_BG, linestyle="-", zorder=1, lw=0.6)
    if hollow:   # giocatore: contorno + riempimento trasparente nel colore principale; simile: solo contorno. Giocatore in primo piano + giocatore simile col colore del suo stemma
        res = radar.draw_radar_compare(
            vals, peer_vals, ax=ax,
            kwargs_radar={"facecolor": to_rgba(ctx.accent, 0.22), "edgecolor": ctx.accent, "lw": 1.4},   # riempimento trasparente come l'area dell'archetipo nello scatter
            kwargs_compare={"facecolor": to_rgba(compare_color or "#222222", 0.22), "edgecolor": compare_color or "#222222", "lw": 1.2},   # stesso riempimento trasparente, nel colore dello stemma
        )
    else:
        res = radar.draw_radar_compare(
            vals, peer_vals, ax=ax,
            kwargs_radar={"facecolor": ctx.accent, "alpha": 0.55, "edgecolor": ctx.accent, "lw": 2},
            kwargs_compare={"facecolor": compare_color or "#4a4a4a", "alpha": 0.10 if compare_color else 0.15,
                            "edgecolor": compare_color or "#222222", "lw": 1.6 if compare_color else 1.1, "linestyle": "--"},
        )
    if extra is not None:   # terzo profilo (es. media del ruolo): solo contorno tratteggiato
        ex_vals, ex_col = extra
        radar.draw_radar(ex_vals, ax=ax, kwargs_radar={"facecolor": "none", "edgecolor": ex_col, "lw": 1.2, "linestyle": ":"})
    # punti del bordo esterno (valore 100) lungo ogni spoke: poligono "tutto 100" disegnato e subito rimosso
    n_before = len(ax.patches)
    radar.draw_radar_compare(list(high), list(high), ax=ax, kwargs_radar={"alpha": 0}, kwargs_compare={"alpha": 0})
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
    if edge is not None and show_nums:   # numero dello score sul bordo del cerchio, spostato leggermente verso l'interno
        for (ex, ey), val in zip(edge, vals):
            norm = float(np.hypot(ex, ey)) or 1.0
            ax.annotate(f"{float(val):.0f}", (ex, ey), xytext=(-RADAR_NUM_INWARD * ex / norm, -RADAR_NUM_INWARD * ey / norm),
                        textcoords="offset points", ha="center", va="center", fontsize=num_fs, fontweight="bold",
                        color=TEXT, zorder=12, annotation_clip=False)
    radar2.draw_param_labels(ax=ax, fontsize=label_fs, color=TEXT, weight="bold")
    for sp in ax.spines.values():
        sp.set_visible(False)
    # ingrandisce leggermente il radar attorno al suo centro
    pos = ax.get_position()
    cx, cy, k = pos.x0 + pos.width / 2, pos.y0 + pos.height / 2 - RADAR_SHIFT * pos.height, scale or RADAR_SCALE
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
        """Posizione del rombo 'peer': media dei giocatori dello stesso ruolo (T-score medio, oppure media dei percentili)."""
        allv = df_pct[c].astype(float).to_numpy()
        pv = ctx.peers_pct[c].astype(float).to_numpy()
        if not len(pv):
            return None
        if METRIC_SCALE == "tscore":
            return float(_bar_scale(pv.mean()))
        return float(np.mean([(allv < v).mean() * 100 for v in pv]))

    def prepare(cols, largest=True, with_marker=False):
        s_ = ctx.rank_series[[c for c in cols if c in ctx.rank_series.index]]
        s_ = s_.nlargest(5) if largest else s_.nsmallest(5)
        def val(c):   # (riempimento barra, numero mostrato)
            if METRIC_SCALE == "tscore":
                v = float(ctx.row_pct[c])
                return float(_bar_scale(v)), v
            p_ = round((df_pct[c].astype(float) < float(ctx.row_pct[c])).mean() * 100)
            return p_, p_

        return [{
            "label": _pretty(c),
            "value": val(c)[0], "shown": val(c)[1],
            "right": f"{ctx.peer_rank_pos[c]}° / {n_peers}",
            "marker": peer_avg_pct(c) if with_marker else None,
            "inv": c in INVERTED_LEAVES,
        } for c in s_.index]

    prepare_top = prepare
    rows_low = prepare(list(ctx.rank_series.index), largest=False)
    on_cols = [c for c, sc_ in LEAF_SCORE.items() if sc_ in IN_POSSESSION_SCORES]
    out_cols = [c for c, sc_ in LEAF_SCORE.items() if sc_ in OUT_POSSESSION_SCORES]
    rows_on, rows_out = prepare_top(on_cols, with_marker=True), prepare_top(out_cols, with_marker=True)

    # profilo (percentili degli score)
    params = [SCORE_LABELS[c] for c in SCORE_COLS]
    peers_score = df_score[df_score["role"] == ctx.role]
    if METRIC_SCALE == "tscore":   # gli score sono gia' T-score: valore del giocatore e media dei pari ruolo
        vals = [round(float(ctx.row_score[c])) for c in SCORE_COLS]
        peer_vals = [round(float(peers_score[c].astype(float).mean())) if len(peers_score) else 50 for c in SCORE_COLS]
    else:
        vals = [round((df_score[c].astype(float) < float(ctx.row_score[c])).mean() * 100) for c in SCORE_COLS]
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



def make_report_scores(player_id: int, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label, dpi,
                out_path: Path, accent: str | None = None, min_minutes: int = 0):
    """Report 3: tutti i 10 score con metriche aggregate, componenti, valore p90 e T-score."""
    ctx = _build_ctx(player_id, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label,
                     min_minutes, accent)

    # tutti i 10 score, in ordine fisso, in due colonne (taglio contiguo che pareggia al meglio le righe)
    blocks = {sc_: _score_items(ctx, sc_) for sc_ in SCORE_COLS}
    best = None
    for cut in range(3, len(SCORE_COLS) - 2):
        hl_ = sum(len(blocks[c]) + 2.3 for c in SCORE_COLS[:cut]); hr_ = sum(len(blocks[c]) + 2.3 for c in SCORE_COLS[cut:])
        if best is None or abs(hl_ - hr_) < best[0]:
            best = (abs(hl_ - hr_), cut, max(hl_, hr_))
    cut, units = best[1], best[2]
    cols_ = [list(SCORE_COLS[:cut]), list(SCORE_COLS[cut:])]
    # stesse dimensioni degli altri report (FIG_W x FIG_H): font e righe si adattano al numero di righe
    ctx.fscale = min(1.0, (FIG_H - 2.55) / units / 0.155)
    fig, gs = _new_figure(ctx)
    gs.update(top=ctx.head_y0 - 0.22 / ctx.H, bottom=0.98 / ctx.H)   # blocchi piu' alti: meno spazio bianco sopra e sotto
    ax_blocks = fig.add_subplot(gs[:, :])
    _draw_header(ctx)
    _draw_score_blocks(ctx, ax_blocks, cols_, blocks)
    return _finalize(ctx, [ax_blocks], out_path, dpi)


def _score_items(ctx, sc):
    """[(livello, etichetta, T-score, T min campione, T max campione, grezzo, tipo)]: metriche aggregate ("a") + componenti ("c")."""
    out = []
    idx_ = ctx.row_score.index
    raws = {c.split("|")[2]: c for c in idx_ if isinstance(c, str) and c.startswith(f"raw|{sc}|")}
    for c in idx_:
        if isinstance(c, str) and c.startswith(f"cmp|{sc}|"):
            _, _, idx, lv, lab = c.split("|", 4)
            col = ctx.df_score[c].astype(float)
            rv, kind = None, ""
            if idx in raws:
                rv, kind = float(ctx.row_score[raws[idx]]), raws[idx].split("|")[-1]
            out.append((int(idx), lv, lab, float(ctx.row_score[c]), float(col.min()), float(col.max()), rv, kind))
    out.sort(key=lambda x: x[0])
    return [x[1:] for x in out]


def _draw_score_blocks(ctx, ax, cols_, blocks):
    """Due colonne della stessa altezza, senza spazio vuoto, con (quasi) lo stesso numero di righe.
    L'unita' di riga e' la stessa ovunque; le altezze delle due colonne si pareggiano con una leggerissima
    dilatazione verticale (stesso font, stessa altezza delle barre)."""
    from matplotlib.patches import FancyBboxPatch
    F = getattr(ctx, "fscale", 1.0)
    FT = BLOCK_TEXT_SCALE   # ingrandimento di nomi delle metriche e numeri (le intestazioni dei blocchi restano uguali)
    _clean_ax(ax)
    HDR, GAP, PAD = 1.9, 0.9, 0.4
    def col_h(cols):
        return sum(HDR + len(blocks[c]) + PAD for c in cols) + GAP * (len(cols) - 1)
    H = max(col_h(c) for c in cols_)
    ax.set_xlim(0, 20.4); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([])
    W = 10.0

    # stessa scala per TUTTE le barre: da 100 - M a M, con M = massimo T-score realmente raggiungibile (99.5 percentile di tutte le
    # metriche mostrate sul campione, sempre < 100); la tacca a T = 50 cade cosi' esattamente a meta' barra
    allt = ctx.df_score[[c for c in ctx.df_score.columns if isinstance(c, str) and c.startswith("cmp|")]].to_numpy(dtype=float)
    bar_hi = float(np.ceil(np.nanpercentile(allt, 99.5))) if METRIC_SCALE == "tscore" else 1.0
    bar_hi = min(max(bar_hi, 60.0), T_MAX)
    bar_lo = 100.0 - bar_hi
    ctx.bar_hi = bar_hi

    def card(x0, y0, sc_, k):
        """k = fattore verticale della colonna (>= 1)"""
        its = blocks[sc_]
        hdr, row = HDR * k, k
        h = hdr + len(its) * row + PAD * k
        ax.add_patch(FancyBboxPatch((x0 + 0.05, y0 + 0.05), W - 0.1, h - 0.1, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc="#ffffff", ec="none", lw=0, zorder=0))
        # titolo come nei pannelli PROFILE / HEATMAP: quadratino colorato + nome; il colore solo attorno al numero dello score
        ax.text(x0 + 0.35, y0 + hdr / 2, "■", fontsize=8 * F, color=ctx.accent, va="center", ha="left", zorder=5)
        ax.text(x0 + 0.95, y0 + hdr / 2, SCORE_LABELS[sc_].upper(), fontsize=9.5 * F, fontweight="bold", va="center", ha="left",
                color=TEXT, zorder=5)
        ax.text(x0 + W - 0.45, y0 + hdr / 2, f"{float(ctx.row_score[sc_]):.0f}", fontsize=10 * F, fontweight="bold",
                va="center", ha="right", color=ctx.on_accent, zorder=5,
                bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc=ctx.accent, ec="none"))
        ax.plot([x0 + 0.3, x0 + W - 0.3], [y0 + hdr - 0.02 * k, y0 + hdr - 0.02 * k], color=LINE, lw=0.8, zorder=3)
        bx0, bw = x0 + W * 0.64, W * 0.24
        for i, (lv, lab, t, tmin, tmax, rv, kind) in enumerate(its):
            y = y0 + hdr + (i + 0.5) * row
            main = lv == "a"
            if main:
                ax.add_patch(plt_rect(x0 + 0.15, y - 0.5 * row, W - 0.3, row, "#f1f1f1"))
            ax.text(x0 + (0.35 if main else 0.85), y, lab, fontsize=(6.4 if main else 5.8) * F * FT, fontweight="bold" if main else "normal",
                    color=TEXT if main else MUTED, va="center", ha="left", zorder=5)
            if rv is not None:   # valore grezzo: p90 (con * = aggiustato per possesso) oppure percentuale
                txt = f"{rv:.1f}%" if kind == "%" else (f"{rv:.2f}*" if kind == "p" else f"{rv:.2f}")
                ax.text(bx0 - 0.25, y, txt, fontsize=(5.8 if main else 5.3) * F * FT, color=MUTED, va="center", ha="right", zorder=5)
            # barra: da T-score minimo a massimo realmente raggiunti dalla metrica sul campione; tacca = media (T = 50)
            frac = lambda v: float(np.clip((v - bar_lo) / (bar_hi - bar_lo), 0, 1)) if METRIC_SCALE == "tscore" else float(np.clip(v, 0, 1))
            h_b = 0.42 if main else 0.30
            ax.add_patch(plt_rect(bx0, y - h_b / 2, bw, h_b, "#dedede" if main else BAR_BG))
            ax.add_patch(plt_rect(bx0, y - h_b / 2, bw * frac(t), h_b, ctx.accent if main else _mix(ctx.accent, "#ffffff", 0.45)))
            if (sc_, lab) in INVERTED:   # metrica "al contrario" (meno e' meglio): segno meno subito dopo la barra
                ax.text(bx0 + bw + 0.12, y, "−", fontsize=(7.5 if main else 6.8) * F * FT, fontweight="bold", color=TEXT if main else MUTED,
                        va="center", ha="left", zorder=5)
            ax.text(x0 + W - 0.4, y, f"{t:.0f}" if METRIC_SCALE == "tscore" else f"{t * 100:.0f}", fontsize=(7.2 if main else 6.2) * F * FT,
                    fontweight="bold" if main else "normal", color=TEXT if main else MUTED, va="center", ha="right", zorder=5)
        return y0 + h

    ax.text(0.1, H + 0.15, "Values to the left of the bars: per 90 min  ·  * defensive actions possession-adjusted  ·  "
            "bars: same scale for all, 100 - M to M (M = max reachable T-score), T-score average = 50 (middle of the bar)  ·  "
            "− after the bar = inverted metric (fewer is better)", fontsize=5.6 * F, color=MUTED, va="top", ha="left", clip_on=False)
    for x0, cols in zip((0.0, 10.4), cols_):
        gaps = GAP * (len(cols) - 1)
        k = (H - gaps) / (col_h(cols) - gaps)
        y = 0.0
        for c in cols:
            y = card(x0, y, c, k) + GAP


def plt_rect(x, y, w, h, color):
    from matplotlib.patches import Rectangle
    return Rectangle((x, y), w, h, facecolor=color, edgecolor="none", linewidth=0, zorder=2)


# ------------------------------------------------------------------
# REPORT 2: archetipo
# ------------------------------------------------------------------
ARCH_COMPONENTS = 6  # componenti PCA usate per il clustering (come nel notebook originale)

# Archetipi definiti sui cluster reali (PCA per 100 tocchi + distribuzione dei tocchi): id cluster -> (nome, descrizione)
ARCHETYPES = {
    "Attacking Midfielder": [
        ("Link-Up Playmaker", "The connective tissue of the attack: he receives more passes than any other type of 10, plays heavily in the opposition half and almost never wastes one, with high accuracy on short, medium, long and final-third passes, plus plenty of carries. Everything flows through him, but he circulates and links rather than finishes."),
        ("Ball Winner", "A number 10 who defends like a midfielder: standout 1v1 defending, tackles and interceptions in both halves, blocked passes and shots, ground duels and a lot of own-half passing. He is there to win the ball back and recycle it, so his shooting and creative numbers stay close to average."),
        ("Second Striker", "The 10 who plays like a second striker: aerial duels at both ends, headed and inside-the-box shots, crosses received and ground duels high up the pitch. Shot-creating take-ons add a dribbling edge, paid for with more possession lost."),
        ("Chance Creator", "The creator of the group: progressive passes, passes into the box, pass expected threat and shot-creating passes stand out, alongside key passes, through balls, crosses and shots from outside the box. He builds chances with the pass and from range rather than by receiving or carrying."),
    ],
    "Centre Back": [
        ("Ball-Playing Defender", "A centre back who starts the attack: he receives more passes than his peers, plays short and progressive passes at a high rate, finds the final third and the box with accuracy, passes in the opposition half and carries the ball out of the back line. Made for a side that dominates possession."),
        ("Box Defender", "The penalty-area guardian: head and foot clearances from the most dangerous zones, aerial duels in his own half, blocked shots and expected goals prevented, with long passes as a release valve. The price is more possession lost close to his own goal."),
        ("Safe-Passing Centre Back", "The low-profile defender: a little above average on own-half and medium passing accuracy, some carries and blocked shots, and nothing else that stands out. A safe, simple, low-risk profile that keeps the structure tidy."),
        ("Aggressive Defender", "The centre back who hunts: the most 1v1 defending, tackles won and ground duels in both halves, recoveries and possession lost high up the pitch, blocked passes, and an unusual number of take-ons and crosses for his position. High risk, high reward."),
    ],
    "Full Back": [
        ("Deep Defender", "A full back who defends like a centre back: head and foot clearances from dangerous zones, aerial duels in his own half, blocked shots and expected goals prevented, plus long passes and plenty of own-half passing. He protects the box more than he joins the attack, and loses the ball more in his own half."),
        ("Duelling Full Back", "A full back built for the fight: the most 1v1 defending, tackles won and ground duels in both halves, blocked passes and recoveries, with fouls won and open-play crosses. Combative and aggressive, he wins the ball high and low but also gives it away when the duel goes wrong."),
        ("Attacking Full Back", "The wide creator: the highest pass expected threat, progressive passes and carries, key passes, expected assists, shot-creating passes and passes into the box, with plenty of passes received in the opposition half. Effectively the team's second playmaker on the flank."),
        ("Build-Up Passer", "The tempo-setter from wide: very high accuracy on short, medium, long and final-third passes in both halves, lots of short and medium passing and passes received. Reliable and low on risk, he moves the ball along rather than finishing the move."),
    ],
    "Midfielder": [
        ("Destroyer", "The destroyer who protects the back line: the most ground duels, 1v1 defending and tackles won in his own half, blocked passes, recoveries, interceptions, aerial duels at both ends and the most fouls committed. Possession lost is the cost of playing so close to the contact."),
        ("Creative Passer", "A midfielder who unlocks defences: the most progressive passes, shot-creating passes and pass expected threat, passes into the box and final third, key passes, through balls, crosses and a taste for shooting from range. He sets up the chance more than he carries it."),
        ("Deep Screener", "A cautious, positional midfielder: lots of own-half and medium passing at above-average accuracy, interceptions at both ends and blocked shots, with little involvement in the final third. He keeps the team compact and the circulation simple."),
        ("Ball-Carrying Midfielder", "The midfielder who takes the ball and moves the team up the pitch: the most passes received, opposition-half passes and carries, high accuracy on short, medium and progressive passes, and frequent carries into the final third."),
    ],
    "Striker": [
        ("Link-Up Forward", "A forward who drifts into midfield to connect play: the most carries, progressive carries and passes received, the highest progressive pass expected threat, opposition-half passing, expected assists and carries into the final third. He links the attack rather than finishing it."),
        ("Target Man", "The forward defined by the air: aerial duels in the opposition half, headed shots, crosses received, fouls won and head clearances, with more aerial duels in his own half too. A target man who wins the first ball and the second."),
        ("Poacher", "The finisher who lives in the area: inside-the-box shots on target, goals, expected goals and goals above expected, with a high xG per shot, plus passes received into the box and progressive passes received. Few touches, high value."),
        ("Pressing Forward", "A forward defined by work rate: fouls committed, interceptions, blocked passes, ground duels at both ends and aerial duels in his own half, with more possession lost and only moderate shooting numbers. He is felt more in the press than in the box."),
    ],
    "Wing Back": [
        ("Attacking Wing Back", "A small group of wing backs who finish and create: goals and shots on target from inside the box, headed finishing, open-play key passes and expected assists, with the highest pass and progressive pass expected threat. Closer to an extra attacker on the flank than a defender."),
        ("Safe-Passing Wing Back", "The secure wing back: own-half and medium passing with high accuracy in both halves, accurate final-third passes, good success in 1v1 and ground duels, and blocked shots. Steady and disciplined, he keeps the ball and the shape."),
        ("Ball-Carrying Wing Back", "A wing back who drives the flank with the ball at his feet: the most carries, progressive carries, carries into the final third and the box, carry expected threat and shot-creating carries, plus passes received, opposition-half passes and passes into the box."),
        ("Defensive Wing Back", "A wing back who defends the wide channel first: 1v1 defending, ground duels and tackles won in his own half, interceptions, blocked passes, foot and head clearances, long passes and fouls committed, with the most possession lost in his own half."),
    ],
    "Winger": [
        ("Pressing Winger", "A winger who harasses defenders and wins the ball in advanced areas: possession lost and ground duels in the opposition half, fouls won, shot-creating defensive actions, recoveries at both ends and take-ons, with some inside-the-box goals. He loses the ball often in the process."),
        ("Playmaking Winger", "A winger who creates with the pass rather than the dribble: medium and long passes in volume, passes into the final third and the box, progressive passes, pass expected threat, shot-creating passes and through balls. More of a wide playmaker than a runner."),
        ("Dribbler", "The winger who drives the team forward alone: the most carries, carry expected threat, progressive carries and carries into the box and the final third, shot-creating carries and take-ons, plus plenty of passes received."),
        ("Defensive Winger", "A winger deployed to protect the flank: head clearances, aerial duels in both halves, fouls committed, 1v1 defending, interceptions, blocked shots and a lot of own-half passing. Nearer to a wide midfielder than an attacker."),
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
    """Valore di ogni feature calcolato SOLO tra i giocatori dello stesso ruolo, indicizzato per playerId.
    METRIC_SCALE = "tscore": T-score del ruolo (50 + 10 z con media e dev.std. dei pari ruolo, z limitato a +-T_CLIP);
    "percentile": percentile 0-1 tra i pari ruolo."""
    feats = [c for c in df_arch.columns if c.startswith(("vol_", "joint_"))]
    sub = df_arch[df_arch["role"] == role].set_index("playerId")[feats].astype(float)
    if METRIC_SCALE != "tscore":
        return sub.rank(pct=True)
    sd = sub.std(ddof=0).replace(0, np.nan)
    return 50.0 + 10.0 * ((sub - sub.mean()) / sd).fillna(0).clip(-T_CLIP, T_CLIP)


def distinctive_metrics(rp: pd.DataFrame, groups: list, g: int, n: int = 5) -> pd.DataFrame:
    """Metriche super caratterizzanti dell'archetipo g (groups = lista di liste di playerId, una per archetipo).
    Devono avere impatto POSITIVO nell'archetipo (media tra pari ruolo alta: T-score o percentile, nella scala corrente) e pesare di piu' li' che negli altri:
      lift = media dell'archetipo - media di tutti gli altri giocatori del ruolo
      gap  = media dell'archetipo - media piu' alta tra gli altri archetipi (>0: e' il suo picco)
    Prima le metriche con media >= soglia alta (percentile 0.60 = T-score 52.5) e gap > 0, ordinate per (lift + gap) / 2;
    se non bastano si riempie con media >= soglia bassa (0.55 = T 51.3) e poi con le restanti, ordinate per lift.
    Restituisce avg, lift, gap (nella scala di rp)."""
    hi_t, lo_t = (52.5, 51.3) if METRIC_SCALE == "tscore" else (0.60, 0.55)
    means = np.vstack([rp[rp.index.isin([int(i) for i in ids])].mean().to_numpy() for ids in groups])
    avg = pd.Series(means[g], index=rp.columns)
    others = np.delete(means, g, axis=0)
    gap = avg - pd.Series(others.max(0), index=rp.columns) if len(others) else avg * 0
    inside = rp.index.isin([int(i) for i in groups[g]])
    lift = avg - rp[~inside].mean()
    df = pd.DataFrame({"avg": avg, "lift": lift, "gap": gap})
    df["score"] = (df["lift"] + df["gap"]) / 2
    tier1 = df[(df["avg"] >= hi_t) & (df["gap"] > 0)].sort_values("score", ascending=False)
    rest = df.drop(tier1.index)
    tier2 = rest[rest["avg"] >= lo_t].sort_values("lift", ascending=False)
    tier3 = rest.drop(tier2.index).sort_values("lift", ascending=False)
    return pd.concat([tier1, tier2, tier3]).head(n)[["avg", "lift", "gap"]]


def make_report_archetype(player_id: int, df_score, df_pct, df_pct_sim, comps, comps_arch, evr, ds_touches, n_sample,
                          update_label, dpi, out_path: Path, accent: str | None = None, min_minutes: int = 0, df_arch=None):
    """df_arch = metriche su cui e' calcolata comps_arch (default: df_pct_sim, cioe' per 100 tocchi grezzi)."""
    df_arch = df_pct_sim if df_arch is None else df_arch
    ctx = _build_ctx(player_id, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label,
                     min_minutes, accent)
    _prepare_peer_ranks(ctx)

    arch = compute_archetypes(df_arch, comps_arch, ctx.role)
    pid_arr = df_arch["playerId"].values[arch["pos"]]
    me = int(np.where(pid_arr == player_id)[0][0])
    my_cluster = int(arch["labels"][me])
    probs = archetype_membership(arch, arch["X"][me])

    # i 3 giocatori piu' simili (PCA sulle metriche per 100 tocchi, senza distribuzione dei tocchi nel campo)
    similar = find_similar_players(ctx.df_pct_sim, ctx.comps, ctx.player_id, top_n=3, only_shared_roles=True)

    fig, gs = _new_figure(ctx, [1.9, 0.8, 1.05])
    ax_pca = fig.add_subplot(gs[0, :])
    ax_fit = fig.add_subplot(gs[1, 0]); ax_desc = fig.add_subplot(gs[1, 1])
    gs_r = gs[2, :].subgridspec(1, 3, wspace=0.0)
    ax_rad = [fig.add_subplot(gs_r[0, i]) for i in range(3)]

    _draw_header(ctx)
    _draw_role_pca(ctx, ax_pca, arch, my_cluster, evr)
    _draw_membership(ctx, ax_fit, arch, probs, my_cluster)
    _draw_description(ctx, ax_desc, arch, my_cluster)

    SHORT = {"score_box_defending": "Defending", "score_deep_ballwinning": "Deep Control", "score_high_turnovers": "High Control"}
    params = [SHORT.get(c, SCORE_LABELS[c]) for c in SCORE_COLS]   # etichette corte: i radar sono piccoli
    vals = [round(float(ctx.row_score[c])) for c in SCORE_COLS]
    last = ctx.player["name"].split()[-1]
    SIM_COL = "#2b2b2b"
    # ogni asse arriva al T-score massimo raggiunto da qualcuno del campione in quello score (radar normalizzato per score)
    highs = [float(np.ceil(df_score[c].astype(float).max())) for c in SCORE_COLS]
    used = []
    if similar is not None and not similar.empty:
        for ax_r, (_, sim) in zip(ax_rad, similar.iterrows()):
            row = df_score.loc[df_score["playerId"] == int(sim["playerId"])]
            if row.empty:
                continue
            sv = [round(float(row.iloc[0][c])) for c in SCORE_COLS]
            logo_sim = load_team_logo(sim["teamId"])
            col_sim = dominant_color(logo_sim, SIM_COL) if logo_sim is not None else SIM_COL
            if _same_color(col_sim, ctx.accent):   # compagni di squadra: stesso colore, uso uno scuro per distinguerli
                col_sim = SIM_COL
            _radar_title(ax_r, f"{_short_name(sim['name']).upper()}  ·  Similarity {float(sim['similarity_score']):.0f}%", logo_sim, col_sim,
                         team_name(sim["teamId"]))
            _draw_radar(ctx, ax_r, params, vals, sv, label_fs=4.0, scale=1.0, compare_color=col_sim, show_nums=False, hollow=True,
                         highs=highs)
            used.append(ax_r)
    for ax_r in ax_rad:
        if ax_r not in used:
            ax_r.axis("off")
    return _finalize(ctx, [ax_pca, ax_fit, ax_desc, *used], out_path, dpi)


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


def _draw_top10(ctx, ax, wing, col, title, unit, group="wingers", dot_col=None, dot_label=None):
    """Top 10 delle ali per `col` (per 90); il giocatore e' evidenziato, se fuori dalla top 10 compare in fondo col suo rank."""
    _clean_ax(ax)
    _panel_title(ctx, ax, title, f"top 10 {group}  ·  {unit}")
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xticks([]); ax.set_yticks([])
    w = wing[["playerId", "name", "teamId", col] + ([dot_col] if dot_col else [])].copy()
    if ctx.player_id not in set(w["playerId"]):
        w = pd.concat([w, pd.DataFrame([{"playerId": ctx.player_id, "name": ctx.player["name"],
                                         "teamId": ctx.player["team"], col: ctx.rates_90[col],
                                         **({dot_col: ctx.rates_90[dot_col]} if dot_col else {})}])], ignore_index=True)
    w = w.sort_values(col, ascending=False, kind="mergesort").reset_index(drop=True)
    w["rank"] = np.arange(1, len(w) + 1)
    top = w.head(10)
    me = w[w["playerId"] == ctx.player_id]
    rows = top if (ctx.player_id in set(top["playerId"])) else pd.concat([top, me])
    n = len(rows)
    vmax = max(float(top[col].max()), float(top[dot_col].max()) if dot_col else 0.0, 1e-9)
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
        if dot_col:   # rombo nero = valore del secondo indicatore (es. gol per 90) sulla stessa scala della barra
            ax.scatter([5.7 + 3.4 * float(r[dot_col]) / vmax], [y], s=22, marker="D", c=TEXT if is_me else "#6a6a6a",
                       edgecolors="#ffffff", linewidths=0.6, zorder=6)
        ax.text(9.3, y, f"{float(r[col]):.2f}", fontsize=7.4, va="center", ha="left", color=TEXT,
                fontweight="bold" if is_me else "normal")
    if dot_label:
        ax.text(5.7, -0.55, dot_label, fontsize=6.2, color=MUTED, ha="left", va="top")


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


# ------------------------------------------------------------------
# REPORT 6: tiri dentro l'area (mappa dei tiri + classifica tra i pari ruolo)
# ------------------------------------------------------------------
BOX_X0, BOX_Y0, BOX_Y1 = 83.5, 21.1, 78.9     # area di rigore in coordinate Opta (come in build_dataset.py)


def _shots_in_box(shots: pd.DataFrame) -> pd.DataFrame:
    """Tiri di PIEDE (no colpi di testa) dentro l'area di rigore."""
    return shots[(shots["x"] >= BOX_X0) & shots["y"].between(BOX_Y0, BOX_Y1) & ~shots["head"].astype(bool)]


BOX_MIN_SHOTS = 5   # tiri di piede nell'area (totali di stagione) per comparire nello scatter dei pari ruolo


def _role_box_table(shots: pd.DataFrame, df_score: pd.DataFrame, role: str) -> pd.DataFrame:
    """Una riga per giocatore del ruolo: tiri, gol e xG (piede, dentro l'area) totali e per 90 minuti."""
    g = _shots_in_box(shots).groupby("playerId").agg(shots_ib=("xg", "size"), goals_ib=("goal", "sum"), xG_ib=("xg", "sum"))
    w = df_score.loc[df_score["role"] == role, ["playerId", "name", "teamId", "minuti_totali"]].merge(g, on="playerId", how="left").fillna(0)
    n90 = (w["minuti_totali"] / MINUTES_UNIT).clip(lower=1e-9)
    w["xg90_ib"], w["goals90_ib"], w["shots90_ib"] = w["xG_ib"] / n90, w["goals_ib"] / n90, w["shots_ib"] / n90
    return w


def _draw_box_scatter(ctx, ax, tab, role):
    _clean_ax(ax)
    _panel_title(ctx, ax, f"FOOT SHOTS INSIDE THE BOX · {role.upper()}S")
    pool = tab[tab["shots_ib"] >= BOX_MIN_SHOTS]
    me = tab[tab["playerId"] == ctx.player_id]
    xc, yc = "xg90_ib", "goals90_ib"
    ax.scatter(pool[xc], pool[yc], s=26, c="#9a9a9a", alpha=0.5, edgecolors="#ffffff", linewidths=0.4, zorder=2)
    hi = max(float(pool[[xc, yc]].max().max()) if len(pool) else 0.0, float(me[[xc, yc]].max().max()) if len(me) else 0.0, 0.1) * 1.08
    ax.plot([0, hi], [0, hi], color="#b5b5b5", lw=0.9, ls="--", zorder=1)   # gol = xG
    ax.text(hi * 0.985, hi * 0.93, "goals = xG", fontsize=6.4, color=MUTED, ha="right", va="top", rotation=0)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.grid(True, color="#ececec", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("xG per 90 (foot shots inside the box)", fontsize=8.5, fontweight="bold", color=TEXT, labelpad=6)
    ax.set_ylabel("Goals per 90 (foot shots inside the box)", fontsize=8.5, fontweight="bold", color=TEXT, labelpad=6)
    ax.tick_params(labelsize=7, colors=MUTED, length=0)
    texts = []
    lab = pool.assign(_s=pool[xc].rank(pct=True) + pool[yc].rank(pct=True)).nlargest(6, "_s")
    for _, r in lab[lab["playerId"] != ctx.player_id].iterrows():
        texts.append(ax.text(r[xc], r[yc], _short_name(r["name"]), fontsize=6.4, color="#5b5b5b", zorder=5))
    for _, r in me.iterrows():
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
    _legend_row(ctx.fig, ax, [(ctx.player["name"].split()[-1], ctx.accent), (f"{role.lower()}s (min. {BOX_MIN_SHOTS} shots)", "#b5b5b5")])


def _draw_box_shots(ctx, ax, sh):
    from matplotlib.lines import Line2D

    pitch = _half_pitch(ax)
    ax.set_ylim(BOX_X0 - 20, 101.5)                      # zoom sull'area e sulla trequarti: mappa piu' leggibile
    ax.add_patch(_box_rect((BOX_Y0, BOX_X0), BOX_Y1 - BOX_Y0, 100 - BOX_X0, ctx.accent_soft))
    n = len(sh)
    _panel_title(ctx, ax, "FOOT SHOTS INSIDE THE BOX", f"{n} shot{'s' if n != 1 else ''}")
    if sh.empty:
        ax.text(50, 90, "no shots inside the box", ha="center", va="center", fontsize=8, color=MUTED, zorder=6)
        return
    ng, g = sh[~sh["goal"]], sh[sh["goal"]]
    for d, head in ((ng[~ng["head"]], False), (ng[ng["head"]], True)):
        if len(d):
            pitch.scatter(d["x"], d["y"], s=40 + d["xg"].fillna(0.05) * 700, c=ctx.accent_soft, edgecolors=ctx.accent,
                          linewidths=1.2, alpha=0.92, marker="D" if head else "o", ax=ax, zorder=6)
    for d, head in ((g[~g["head"]], False), (g[g["head"]], True)):
        if len(d):
            pitch.scatter(d["x"], d["y"], s=70 + d["xg"].fillna(0.1) * 700, c=ctx.accent, edgecolors=TEXT, linewidths=1.2,
                          marker="D" if head else "*", ax=ax, zorder=7)
    hs = [Line2D([], [], marker="*", ls="", mfc=ctx.accent, mec=TEXT, ms=9, label="goal"),
          Line2D([], [], marker="o", ls="", mfc=ctx.accent_soft, mec=ctx.accent, ms=6, label="no goal"),
          Line2D([], [], ls="", label="size = xG")]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=6.8,
              handletextpad=0.3, columnspacing=1.4)


def _box_rect(xy, w, h, color):
    from matplotlib.patches import Rectangle
    return Rectangle(xy, w, h, facecolor=color, edgecolor="none", alpha=0.35, zorder=1)


def _draw_box_numbers(ctx, ax, sh):
    """Gol, xG e differenza (gol - xG) subito sotto la mappa dei tiri (coordinate dell'asse del pitch: seguono il suo ingombro reale)."""
    goals, xg = int(sh["goal"].sum()), float(sh["xg"].sum())
    diff = goals - xg
    dcol = "#2e8b57" if diff > 0.005 else ("#c0392b" if diff < -0.005 else TEXT)
    kw = dict(transform=ax.transAxes, ha="center", va="center", clip_on=False)
    for i, (val, lab, col) in enumerate(((f"{goals}", "GOALS", TEXT), (f"{xg:.2f}", "xG", TEXT), (f"{diff:+.2f}", "GOALS − xG", dcol))):
        xc = (2 * i + 1) / 6
        ax.text(xc, -0.38, val, fontsize=22, fontweight="bold", color=col, **kw)
        ax.text(xc, -0.53, lab, fontsize=7.4, color=MUTED, fontweight="bold", **kw)
    for xl in (1 / 3, 2 / 3):
        ax.plot([xl, xl], [-0.59, -0.29], color=LINE, lw=0.8, transform=ax.transAxes, clip_on=False)


def make_report_shots(player_id: int, df_score, df_pct, df_pct_sim, comps, ds, ds_touches, shots, n_sample, update_label, dpi,
                      out_path: Path, accent: str | None = None, min_minutes: int = 0):
    """Report 6: tiri di piede dentro l'area (scatter xG/gol per 90 tra i pari ruolo, pitch con gol/xG/differenza, top 10 per xG)."""
    from matplotlib.gridspec import GridSpec

    ctx = _build_ctx(player_id, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label, min_minutes, accent)
    ctx.ds_player = ds.loc[ds["playerId"] == player_id].iloc[0]
    role = df_score.loc[df_score["playerId"] == player_id, "role"].iloc[0]
    tab = _role_box_table(shots, df_score, role)
    n90 = max(float(ctx.ds_player["minuti_totali"]) / MINUTES_UNIT, 1e-9)
    sh = _shots_in_box(shots[shots["playerId"] == player_id])
    ctx.rates_90 = {"xg90_ib": float(sh["xg"].sum()) / n90, "goals90_ib": float(sh["goal"].sum()) / n90}
    if ctx.player_id not in set(tab["playerId"]):   # giocatore fuori dal ruolo (non dovrebbe succedere): lo aggiungiamo
        tab = pd.concat([tab, pd.DataFrame([{"playerId": player_id, "name": ctx.player["name"], "teamId": ctx.player["team"],
                                              "shots_ib": len(sh), "xg90_ib": ctx.rates_90["xg90_ib"],
                                              "goals90_ib": ctx.rates_90["goals90_ib"]}])], ignore_index=True)

    fig, _ = _new_figure(ctx)
    H = ctx.H
    ctx.gs = GridSpec(2, 2, figure=fig, height_ratios=[1.7, 1.4], width_ratios=[1.12, 1.0], hspace=0.30, wspace=0.16,
                      left=0.06, right=0.965, top=ctx.head_y0 - 0.62 / H, bottom=1.2 / H)
    ax_sc = fig.add_subplot(ctx.gs[0, :])
    ax_p = fig.add_subplot(ctx.gs[1, 0]); ax_b = fig.add_subplot(ctx.gs[1, 1])
    _draw_header(ctx)
    _draw_box_scatter(ctx, ax_sc, tab, role)
    _draw_box_shots(ctx, ax_p, sh)
    ax_p.set_anchor("N")   # il pitch resta attaccato in alto: il titolo e' alla stessa altezza di quello della classifica
    _draw_box_numbers(ctx, ax_p, sh)
    _draw_top10(ctx, ax_b, tab[tab["shots_ib"] >= 1], "xg90_ib", "XG PER 90", "foot shots inside the box", group=role.lower() + "s",
                dot_col="goals90_ib", dot_label="bar = xG per 90   ◆ = goals per 90")
    return _finalize(ctx, [ax_sc, ax_p, ax_b], out_path, dpi)



# ------------------------------------------------------------------
# REPORT 7: TRANSFER FIT (il giocatore come acquisto per una squadra: default Arsenal)
# ------------------------------------------------------------------
TRANSFER_TEAM = "Arsenal"
TRANSFER_MIN_MINUTES = 150   # minuti minimi (nel campione) per contare un giocatore della squadra come "titolare" del ruolo
# peso delle tre componenti del fit (somma 1)
FIT_WEIGHTS = {"style": 0.40, "upgrade": 0.30, "quality": 0.30}
UPGRADE_SLOPE = 5.0          # punti di fit per ogni punto T di miglioramento pesato sui titolari di ruolo (0 punti T = 50%)
TEAM_STYLE_STATS = [          # (colonna di team_matches.csv, etichetta, formato, inversa: meno e' piu' difensivo ma si mostra comunque il percentile)
    ("poss", "Possession", "{:.0%}"), ("passes", "Passes", "{:.0f}"), ("shots", "Shots", "{:.1f}"),
    ("xg", "xG", "{:.2f}"), ("opp_shots", "Shots conceded", "{:.1f}"), ("opp_xg", "xG conceded", "{:.2f}"),
    ("tackles", "Tackles", "{:.1f}"), ("interceptions", "Interceptions", "{:.1f}"), ("fouls", "Fouls", "{:.1f}"),
]


def _resolve_team(query) -> int:
    """Nome (anche approssimato) o teamId -> teamId."""
    try:
        tid = int(query)
        if tid in TEAM_NAMES:
            return tid
    except (TypeError, ValueError):
        pass
    low = {n.lower(): t for t, n in TEAM_NAMES.items()}
    q = str(query).lower().strip()
    if q in low:
        return low[q]
    hits = [t for n, t in low.items() if q in n]
    if len(hits) == 1:
        return hits[0]
    m = difflib.get_close_matches(q, list(low), n=1, cutoff=0.6)
    if m:
        return low[m[0]]
    raise SystemExit(f"squadra '{query}' non trovata")


def _load_team_matches(path: Path | None = None):
    cands = ([path] if path else []) + [Path("team_matches.csv"), DATASET.parent / "team_matches.csv"]
    try:
        cands.append(Path(__file__).resolve().parent / "team_matches.csv")
    except NameError:   # notebook: __file__ non esiste
        pass
    for p in cands:
        if p is not None and Path(p).exists():
            try:
                return pd.read_csv(p)
            except Exception:  # noqa: BLE001
                pass
    return None


def _team_game_model(tm, team_id: int):
    """Stile di gioco della squadra: media per partita di ogni statistica e posizione (percentile 0-100) tra tutte le squadre."""
    if tm is None or "teamId" not in tm.columns:
        return []
    rows = []
    for col, label, fmt in TEAM_STYLE_STATS:
        if col not in tm.columns:
            continue
        g = tm.groupby("teamId")[col].mean()
        if team_id not in g.index or len(g) < 4:
            continue
        v = float(g[team_id])
        rows.append({"label": label, "value": float((g < v).mean() * 100), "shown": float((g < v).mean() * 100),
                     "right": fmt.format(v) + f"  ·  {int((g > v).sum() + 1)}° / {len(g)}"})
    return rows


def transfer_fit_model(player_id: int, team_id: int, df_score, df_pct):
    """
    Calcola il fit tra giocatore e squadra di destinazione. Tutto in T-score.
      * stile della squadra = scostamento medio (pesato per minuti) dei suoi giocatori dalla media del loro ruolo, per ognuno dei 9 score;
      * titolari di ruolo = giocatori della squadra con lo stesso ruolo (pesati per minuti);
      * Style fit  = (somiglianza al profilo dei titolari di ruolo + allineamento allo stile della squadra) / 2, ognuna espressa come
                     percentuale di pari ruolo del campionato che stanno PIU' lontani (50 = candidato medio);
      * Upgrade    = 50 + UPGRADE_SLOPE x (differenza media pesata dei 9 score contro i titolari di ruolo), tra 0 e 100;
      * Quality    = percentile del giocatore tra i pari ruolo, sul punteggio pesato con le priorita' della squadra.
    """
    sc = df_score.set_index("playerId")
    me = sc.loc[player_id]
    role = df_pct.loc[df_pct["playerId"] == player_id, "role"].iloc[0]
    S = df_score[df_score["role"] == role].copy()
    role_mean = S[SCORE_COLS].astype(float).mean()
    team = df_score[df_score["teamId"] == team_id].copy()
    team = team[team["playerId"] != player_id]
    if team.empty:
        raise SystemExit(f"nessun giocatore di {team_name(team_id)} nel campione")
    wmin = team["minuti_totali"].astype(float)
    # stile: scostamento dal ruolo, per ruolo
    dev = team[SCORE_COLS].astype(float).values - np.vstack([
        df_score[df_score["role"] == r][SCORE_COLS].astype(float).mean().values for r in team["role"]])
    style = pd.Series((dev * wmin.values[:, None]).sum(0) / wmin.sum(), index=SCORE_COLS)
    # titolari di ruolo
    inc = team[(team["role"] == role) & (team["minuti_totali"] >= TRANSFER_MIN_MINUTES)].sort_values("minuti_totali", ascending=False)
    fallback = inc.empty
    if fallback:   # la squadra non ha nessuno in quel ruolo: si usa il profilo medio della squadra
        inc_vec = team[SCORE_COLS].astype(float).mul(wmin, axis=0).sum() / wmin.sum()
    else:
        inc_vec = inc[SCORE_COLS].astype(float).mul(inc["minuti_totali"], axis=0).sum() / inc["minuti_totali"].sum()
    # priorita' della squadra: peso maggiore agli score in cui eccelle
    w = 1.0 + np.clip(style.values, 0, None) / 5.0
    w = pd.Series(w / w.mean(), index=SCORE_COLS)

    def parts(vec):
        v = vec.astype(float)
        d = v - role_mean
        sim_d = float(np.sqrt(((v - inc_vec) ** 2).mean()))
        den = np.linalg.norm(d) * np.linalg.norm(style) or 1.0
        return sim_d, float(np.dot(d, style) / den), float((w * v).sum() / w.sum())

    allp = np.array([parts(S.loc[i, SCORE_COLS]) for i in S.index])      # un riga per pari ruolo
    mine = parts(me[SCORE_COLS])
    sim_pct = float((allp[:, 0] > mine[0]).mean() * 100)                 # piu' vicino dei pari ruolo
    ali_pct = float((allp[:, 1] < mine[1]).mean() * 100)                 # piu' allineato
    style_fit = (sim_pct + ali_pct) / 2
    diff = float((w * (me[SCORE_COLS].astype(float) - inc_vec)).sum() / w.sum())
    upgrade_fit = float(np.clip(50 + UPGRADE_SLOPE * diff, 0, 100))
    quality_fit = float((allp[:, 2] < mine[2]).mean() * 100)
    fit = (FIT_WEIGHTS["style"] * style_fit + FIT_WEIGHTS["upgrade"] * upgrade_fit + FIT_WEIGHTS["quality"] * quality_fit)
    inc_w = float((w * inc_vec).sum() / w.sum())
    best_inc = (float((inc[SCORE_COLS].astype(float).mul(w, axis=1).sum(axis=1) / w.sum()).max()) if not fallback else inc_w)
    mine_w = mine[2]
    if fit < 0:
        fit = 0.0
    if fallback:
        role_txt = "No direct competitor in the squad"
    elif mine_w >= best_inc:
        role_txt = "Starter-level upgrade"
    elif mine_w >= inc_w:
        role_txt = "Competes for a starting spot"
    else:
        role_txt = "Rotation option"
    verdict = ("Excellent fit" if fit >= 75 else "Good fit" if fit >= 60 else "Partial fit" if fit >= 45 else "Weak fit")
    return dict(role=role, fit=float(fit), style_fit=style_fit, sim_pct=sim_pct, ali_pct=ali_pct, upgrade_fit=upgrade_fit,
                quality_fit=quality_fit, style=style, weights=w, inc=inc, inc_vec=inc_vec, role_mean=role_mean, fallback=fallback,
                role_txt=role_txt, verdict=verdict, diff=diff)


def _draw_fit_panel(ctx, ax, m, team_label):
    """Percentuale di fit in grande + le tre componenti + ruolo atteso in squadra."""
    _clean_ax(ax); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xticks([]); ax.set_yticks([])
    _panel_title(ctx, ax, "TRANSFER FIT", f"{ctx.player['name'].split()[-1]} to {team_label}")
    ax.text(0.25, 8.3, f"{m['fit']:.0f}%", fontsize=46, fontweight="bold", color=ctx.accent, va="center", ha="left")
    ax.text(0.30, 6.55, m["verdict"], fontsize=11, fontweight="bold", color=TEXT, va="center", ha="left")
    ax.text(0.30, 5.95, m["role_txt"], fontsize=8.5, color=MUTED, va="center", ha="left")
    comps = [("Style fit", m["style_fit"], FIT_WEIGHTS["style"]),
             ((f"Level vs {team_label} squad" if m["fallback"] else f"Upgrade on {team_label} {ctx.role.lower()}s"), m["upgrade_fit"], FIT_WEIGHTS["upgrade"]),
             ("Quality vs same-role peers", m["quality_fit"], FIT_WEIGHTS["quality"])]
    ys = [4.1, 2.75, 1.4]
    for (lab, val, wt), y in zip(comps, ys):
        ax.text(0.25, y + 0.5, lab, fontsize=8, fontweight="bold", color=TEXT, va="bottom", ha="left")
        ax.text(9.0, y + 0.5, f"weight {wt:.0%}", fontsize=6.5, color=MUTED, va="bottom", ha="right")
        ax.barh(y, 8.5, height=0.36, left=0.25, color=BAR_BG, edgecolor="none", zorder=1)
        ax.barh(y, 8.5 * val / 100, height=0.36, left=0.25, color=ctx.accent, edgecolor="none", zorder=3)
        ax.text(8.95, y, f"{val:.0f}", fontsize=8.5, fontweight="bold", color=TEXT, va="center", ha="left")
    inc = m["inc"]
    if m["fallback"]:
        txt = f"No {ctx.role.lower()} in the {team_label} sample: compared with the team average profile"
    else:
        names = ", ".join(f"{_short_name(r['name'])} ({int(r['minuti_totali'])}')" for _, r in inc.head(3).iterrows())
        txt = f"Competes with: {names}"
    ax.text(0.25, 0.35, txt, fontsize=6.8, color=MUTED, va="center", ha="left", style="italic")


def _draw_style_diverging(ctx, ax, m, team_label, team_col):
    """Per ognuno dei 9 score: stile della squadra (scostamento dalla media del ruolo) e scostamento del giocatore."""
    _clean_ax(ax)
    _panel_title(ctx, ax, f"{team_label.upper()} STYLE VS HIS", "T-score vs role average")
    names = [SCORE_LABELS[c] for c in SCORE_COLS]
    team_d = m["style"].values
    me = ctx.row_score[SCORE_COLS].astype(float).values - m["role_mean"].values
    lim = max(6.0, float(np.ceil(max(np.abs(team_d).max(), np.abs(me).max()) / 2) * 2) + 2)
    n = len(names)
    ys = np.arange(n)[::-1]
    ax.set_xlim(-lim, lim); ax.set_ylim(-0.8, n - 0.2)
    ax.axvline(0, color=TEXT, lw=0.8, zorder=2)
    for x in range(-int(lim) // 2 * 2, int(lim) + 1, 2):
        if x:
            ax.axvline(x, color=BAR_BG, lw=0.5, zorder=0)
    imp = m["weights"].values
    for y, nm, td, pd_, wi in zip(ys, names, team_d, me, imp):
        ax.barh(y, td, height=0.42, color=_mix(team_col, "#ffffff", 0.35), edgecolor="none", zorder=3)
        ax.plot([pd_], [y], marker="D", ms=6.2, mfc=ctx.accent, mec="#ffffff", mew=0.9, zorder=6)
        ax.text(-lim, y + 0.36, nm, fontsize=7.4, fontweight="bold", color=TEXT, ha="left", va="bottom")
    ax.set_yticks([]); ax.tick_params(axis="x", labelsize=6.5, length=0)
    ax.set_xticks(range(-int(lim) // 2 * 2, int(lim) + 1, 4) if lim > 8 else range(-int(lim) // 2 * 2, int(lim) + 1, 2))
    _legend_row(ctx.fig, ax, [(f"{team_label} squad", _mix(team_col, "#ffffff", 0.35)), (ctx.player["name"].split()[-1], ctx.accent)], y=1.105)


def make_report_transfer(player_id: int, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label, dpi,
                         out_path: Path, accent: str | None = None, min_minutes: int = 0, team: str | int = TRANSFER_TEAM,
                         team_matches=None):
    ctx = _build_ctx(player_id, df_score, df_pct, df_pct_sim, comps, ds_touches, n_sample, update_label, min_minutes, accent)
    _prepare_peer_ranks(ctx)
    tid = _resolve_team(team)
    tlabel = team_name(tid)
    m = transfer_fit_model(player_id, tid, df_score, df_pct)
    tlogo = load_team_logo(tid)
    tcol = dominant_color(tlogo, "#c8102e") if tlogo is not None else "#c8102e"
    if _same_color(tcol, ctx.accent):
        tcol = "#2b2b2b"

    # radar: giocatore, titolari di ruolo della squadra (tratteggiato), media del ruolo (puntinato)
    params = [SCORE_LABELS[c] for c in SCORE_COLS]
    vals = [round(float(ctx.row_score[c])) for c in SCORE_COLS]
    inc_vals = [round(float(m["inc_vec"][c])) for c in SCORE_COLS]
    role_vals = [round(float(m["role_mean"][c])) for c in SCORE_COLS]
    highs = [float(np.ceil(df_score[c].astype(float).max())) for c in SCORE_COLS]

    fig, gs = _new_figure(ctx, [1.25, 1.25, 1.15])
    ax_fit = fig.add_subplot(gs[0, 0]); ax_rad = fig.add_subplot(gs[0, 1])
    ax_sty = fig.add_subplot(gs[1, 0]); ax_mod = fig.add_subplot(gs[1, 1])
    ax_add = fig.add_subplot(gs[2, 0]); ax_gap = fig.add_subplot(gs[2, 1])
    _draw_header(ctx)

    _draw_fit_panel(ctx, ax_fit, m, tlabel)

    _panel_title(ctx, ax_rad, "PROFILE")
    _draw_radar(ctx, ax_rad, params, vals, inc_vals, label_fs=7.5, num_fs=6.5, compare_color=tcol, show_nums=False,
                hollow=True, highs=highs, extra=(role_vals, "#7a7a7a"))
    leg = f"{tlabel} {ctx.role.lower()}" + ("" if not m["fallback"] else " (team avg.)")
    _legend_row(fig, ax_rad, [(ctx.player["name"].split()[-1], ctx.accent), (leg, tcol), (f"avg. {ctx.role.lower()}", "#7a7a7a")], y=1.105)

    _draw_style_diverging(ctx, ax_sty, m, tlabel, tcol)

    mrows = _team_game_model(team_matches, tid)
    if mrows:
        _draw_metric_bars(ctx, ax_mod, mrows[:6], f"{tlabel.upper()} GAME MODEL", "per match, rank among all teams", muted=False)
    else:
        _clean_ax(ax_mod); _panel_title(ctx, ax_mod, f"{tlabel.upper()} GAME MODEL")
        ax_mod.text(0.5, 0.5, "team_matches.csv not found", ha="center", va="center", fontsize=8, color=MUTED, transform=ax_mod.transAxes)

    # cosa porta / cosa manca rispetto ai titolari di ruolo della squadra (singole sotto-metriche, T-score)
    leaf = [c for c in ctx.rank_series.index]
    pc = df_pct.set_index("playerId")
    if m["fallback"]:
        ref_ids = df_score.loc[df_score["teamId"] == tid, "playerId"].tolist()
    else:
        ref_ids = m["inc"]["playerId"].tolist()
    ref = pc.loc[[i for i in ref_ids if i in pc.index], leaf].astype(float)
    if m["fallback"] or ref.empty:
        refv = ref.mean()
    else:
        wts = m["inc"].set_index("playerId").loc[ref.index, "minuti_totali"].astype(float)
        refv = ref.mul(wts, axis=0).sum() / wts.sum()
    mev = ctx.row_pct[leaf].astype(float)
    sgn = pd.Series({c: (-1.0 if c in INVERTED_LEAVES else 1.0) for c in leaf})
    delta = (mev - refv) * sgn                         # positivo = meglio dei titolari (le metriche "al contrario" sono ribaltate)
    wscore = pd.Series({c: float(m["weights"].get(LEAF_SCORE.get(c), 1.0)) if LEAF_SCORE.get(c) in m["weights"].index else 1.0 for c in leaf})
    rank = delta * wscore

    def rows_for(cols):
        return [{"label": _pretty(c), "value": float(_bar_scale(mev[c])), "shown": float(mev[c]), "marker": float(_bar_scale(refv[c])),
                 "right": f"{delta[c]:+.0f} vs {tlabel}", "inv": c in INVERTED_LEAVES} for c in cols]

    _draw_metric_bars(ctx, ax_add, rows_for(rank.nlargest(5).index), "WHAT HE ADDS", f"vs {tlabel} {ctx.role.lower()}s (diamond)")
    _draw_metric_bars(ctx, ax_gap, rows_for(rank.nsmallest(5).index), "WHAT HE LACKS", f"vs {tlabel} {ctx.role.lower()}s (diamond)", muted=True)
    return _finalize(ctx, [ax_fit, ax_rad, ax_sty, ax_mod, ax_add, ax_gap], out_path, dpi)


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
            unit = "T-score" if METRIC_SCALE == "tscore" else "percentile"
            fm = "{:.1f}" if METRIC_SCALE == "tscore" else "{:.2f}"
            print(f"\nCluster {c}  (n={len(sel)})   [media {unit} tra pari ruolo | scarto vs resto del ruolo | scarto vs miglior altro archetipo]")
            print("\n".join(f"{_pretty(m):<52s}{fm.format(r['avg'])}  ({r['lift']:+.1f} | {r['gap']:+.1f})" if METRIC_SCALE == "tscore"
                            else f"{_pretty(m):<52s}{r['avg']:.2f}  ({r['lift']:+.2f} | {r['gap']:+.2f})" for m, r in dm.iterrows()))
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
    ap.add_argument("--shots", type=Path, default=SHOTS_FILE, help="tutti i tiri con xG (output di build_dataset.py), per il report 6")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--dpi", type=int, default=DPI)
    ap.add_argument("--font", default=None, help="nome del font (es. Montserrat); default: primo disponibile")
    ap.add_argument("--font-dir", type=Path, default=None, help="cartella con file .ttf/.otf da registrare")
    ap.add_argument("--type", choices=["profile", "archetype", "scores", "takeon", "carry", "shots", "transfer", "both", "all"], default="all",
                    help="profile = report 1, archetype = report 2 (PCA del ruolo + archetipi), scores = report 3 (10 score con "
                         "sotto-metriche), takeon = report 4 (take-on delle ali), carry = report 5 (carry delle ali), "
                         "both = report 1+2, all = tutti (default)")
    ap.add_argument("--team", default=TRANSFER_TEAM,
                    help="squadra di destinazione per --type transfer (report 7: fit come acquisto), default Arsenal")
    ap.add_argument("--team-matches", type=Path, default=None, help="team_matches.csv per il 'game model' del report 7")
    ap.add_argument("--arch-per", choices=["touches", "minutes"], default="touches",
                    help="base delle metriche per PCA/cluster degli archetipi: touches = per 100 tocchi (default), "
                         "minutes = per 90 minuti")
    ap.add_argument("--list-archetypes", action="store_true",
                    help="stampa archetipi di ogni ruolo con le metriche piu' impattanti e termina")
    ap.add_argument("--members", action="store_true", help="con --list-archetypes: elenca anche i giocatori")
    ap.add_argument("--by-role", action="store_true",
                    help="T-score (metriche e score) calcolati solo tra i giocatori dello stesso ruolo invece che su tutto il campione")
    ap.add_argument("--accent", default=None, help="colore principale (hex, es. '#e21a2c'); default: dal logo")
    args = ap.parse_args(argv)
    if not args.players and not args.id and not args.list_archetypes:
        ap.error("indica almeno un giocatore (nome o --id)")

    print("Font:", setup_font(args.font, args.font_dir)[0])
    ds = load_dataset(args.dataset)
    min_minutes = min_minutes_required(ds)
    df_score, df_pct = build_features(ds, per="minutes", by_role=args.by_role)      # metriche generali
    _, df_pct_sim = build_features(ds, per="touches")          # solo per la similarita'
    assert (df_pct["playerId"].values == df_pct_sim["playerId"].values).all()
    touches = pd.read_csv(args.touches)
    comps, var, _ = fit_pca(df_pct_sim)                        # similarita': solo metriche per 100 tocchi (niente distribuzione dei tocchi)
    df_arch = build_arch_features(df_pct_sim) if args.arch_per == "touches" else df_pct   # singole sotto-stats grezze per 100 tocchi
    comps_arch, var_a, evr_arch = fit_pca(df_arch, clip=T_CLIP)             # archetipi: solo metriche (nessuna distribuzione dei tocchi)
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
    shots_df = None
    tm_df = None
    for pid in targets:
        nm = df_score.loc[df_score["playerId"] == pid, "name"].iloc[0]
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in nm.replace(" ", "_"))
        if args.type in ("profile", "both", "all"):
            out = args.out_dir / f"player_report_{safe}_{pid}.png"
            make_report(pid, df_score, df_pct, df_pct_sim, comps, touches, len(df_pct), update, args.dpi, out,
                        accent=args.accent, min_minutes=min_minutes)
            print(f"-> {out}")
        if args.type in ("scores", "all"):
            out = args.out_dir / f"player_report_scores_{safe}_{pid}.png"
            make_report_scores(pid, df_score, df_pct, df_pct_sim, comps, touches, len(df_pct), update, args.dpi, out,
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
        if args.type in ("shots", "all"):
            if shots_df is None:
                if not args.shots.exists():
                    msg = f"{args.shots} non trovato: rigenera il dataset con l'ultimo build_dataset.py (crea shots.csv.gz)"
                    if args.type == "shots":
                        raise SystemExit(msg)
                    print("  ! report tiri saltato: " + msg, file=sys.stderr)
                    shots_df = False
                else:
                    shots_df = pd.read_csv(args.shots)
            if shots_df is not False:
                out = args.out_dir / f"player_report_shots_{safe}_{pid}.png"
                make_report_shots(pid, df_score, df_pct, df_pct_sim, comps, ds, touches, shots_df, len(df_pct), update, args.dpi,
                                  out, accent=args.accent, min_minutes=min_minutes)
                print(f"-> {out}")
        if args.type == "transfer" or (args.type == "all" and
                                       int(df_score.loc[df_score["playerId"] == pid, "teamId"].iloc[0]) != _resolve_team(args.team)):
            if tm_df is None:
                _t = _load_team_matches(args.team_matches)
                tm_df = _t if _t is not None else False
            out = args.out_dir / f"player_report_transfer_{safe}_{pid}.png"
            make_report_transfer(pid, df_score, df_pct, df_pct_sim, comps, touches, len(df_pct), update, args.dpi, out,
                                 accent=args.accent, min_minutes=min_minutes, team=args.team,
                                 team_matches=tm_df if tm_df is not False else None)
            print(f"-> {out}")
        if args.type in ("archetype", "both", "all"):
            out = args.out_dir / f"player_report_archetype_{safe}_{pid}.png"
            make_report_archetype(pid, df_score, df_pct, df_pct_sim, comps, comps_arch, evr_arch, touches, len(df_pct), update,
                                  args.dpi, out, accent=args.accent, min_minutes=min_minutes, df_arch=df_arch)
            print(f"-> {out}")


if __name__ == "__main__":
    main()
