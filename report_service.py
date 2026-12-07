"""Logica dell'app (senza Streamlit, cosi' si puo' testare da sola): prepara i dati e genera i report 1 e 2."""
from __future__ import annotations

import datetime as dt
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

import player_report as pr  # noqa: E402


@dataclass
class Prepared:
    ds: pd.DataFrame
    df_score: pd.DataFrame
    df_pct: pd.DataFrame
    df_pct_sim: pd.DataFrame
    touches: pd.DataFrame
    comps: object
    comps_arch: object
    evr_arch: object
    df_arch: pd.DataFrame
    min_minutes: float
    font: str


def prepare(dataset_path: Path, touches_path: Path) -> Prepared:
    """Stessi passaggi di player_report.main(): metriche, percentili, PCA di similarita' e PCA degli archetipi."""
    font = pr.setup_font(None, Path(__file__).parent / "fonts")[0]
    ds = pr.load_dataset(dataset_path)
    min_minutes = pr.min_minutes_required(ds)
    df_score, df_pct = pr.build_features(ds, per="minutes")        # metriche generali (per 90)
    _, df_pct_sim = pr.build_features(ds, per="touches")            # similarita' (per 100 tocchi)
    touches = pd.read_csv(touches_path)
    zones = pr.touch_zone_matrix(touches, df_pct_sim["playerId"].values)
    comps, _, _ = pr.fit_pca(df_pct_sim, zones)
    comps_arch, _, evr_arch = pr.fit_pca(df_pct_sim)                # archetipi: solo metriche, per 100 tocchi
    return Prepared(ds, df_score, df_pct, df_pct_sim, touches, comps, comps_arch, evr_arch, df_pct_sim, min_minutes, font)


def player_options(p: Prepared) -> pd.DataFrame:
    """Elenco dei giocatori del campione per la selezione (nome, squadra, ruolo, minuti)."""
    s = p.df_score[["playerId", "name", "teamId", "role", "minuti_totali"]].copy()
    s["team"] = [pr.team_name(t) for t in s["teamId"]]
    s["label"] = s["name"] + "  ·  " + s["team"].astype(str) + "  ·  " + s["role"].astype(str)
    return s.sort_values("name").reset_index(drop=True)


def render_reports(p: Prepared, player_id: int, dpi: int = 200, accent: str | None = None,
                   update_label: str | None = None) -> dict[str, bytes]:
    """Genera report 1 (profile) e report 2 (archetype): restituisce {nome_file: bytes_png}."""
    update = update_label or dt.date.today().strftime("%d.%m.%Y")
    nm = p.df_score.loc[p.df_score["playerId"] == player_id, "name"].iloc[0]
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in nm.replace(" ", "_"))
    out: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp:
        f1 = Path(tmp) / f"player_report_{safe}_{player_id}.png"
        pr.make_report(player_id, p.df_score, p.df_pct, p.df_pct_sim, p.comps, p.touches, len(p.df_pct), update, dpi, f1,
                       accent=accent, min_minutes=p.min_minutes)
        f2 = Path(tmp) / f"player_report_archetype_{safe}_{player_id}.png"
        pr.make_report_archetype(player_id, p.df_score, p.df_pct, p.df_pct_sim, p.comps, p.comps_arch, p.evr_arch,
                                 p.touches, len(p.df_pct), update, dpi, f2, accent=accent, min_minutes=p.min_minutes,
                                 df_arch=p.df_arch)
        for f in (f1, f2):
            out[f.name] = f.read_bytes()
    return out
