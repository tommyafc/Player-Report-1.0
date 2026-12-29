"""Logica dell'app (senza Streamlit, cosi' si puo' testare da sola): prepara i dati e genera i report 1, 2, 3 e 7 (transfer fit)."""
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


def prepare(dataset_path: Path, touches_path: Path, by_role: bool = False) -> Prepared:
    """Stessi passaggi di player_report.main(): metriche, percentili, PCA di similarita' e PCA degli archetipi."""
    font = pr.setup_font(None, Path(__file__).parent / "fonts")[0]
    ds = pr.load_dataset(dataset_path)
    min_minutes = pr.min_minutes_required(ds)
    df_score, df_pct = pr.build_features(ds, per="minutes", by_role=by_role)   # metriche generali (per 90); by_role: T-score solo tra pari ruolo
    _, df_pct_sim = pr.build_features(ds, per="touches")            # similarita' (per 100 tocchi)
    touches = pd.read_csv(touches_path)
    zones = pr.touch_zone_matrix(touches, df_pct_sim["playerId"].values)
    comps, _, _ = pr.fit_pca(df_pct_sim)                            # similarita': solo metriche, senza distribuzione dei tocchi
    df_arch = pr.build_arch_features(df_pct_sim)                    # archetipi: singole sotto-stats grezze per 100 tocchi
    comps_arch, _, evr_arch = pr.fit_pca(df_arch, clip=pr.T_CLIP)   # (nessuna distribuzione dei tocchi)
    return Prepared(ds, df_score, df_pct, df_pct_sim, touches, comps, comps_arch, evr_arch, df_arch, min_minutes, font)


def player_options(p: Prepared) -> pd.DataFrame:
    """Elenco dei giocatori del campione per la selezione (nome, squadra, ruolo, minuti)."""
    s = p.df_score[["playerId", "name", "teamId", "role", "minuti_totali"]].copy()
    s["team"] = [pr.team_name(t) for t in s["teamId"]]
    s["label"] = s["name"] + "  ·  " + s["team"].astype(str) + "  ·  " + s["role"].astype(str)
    return s.sort_values("name").reset_index(drop=True)


def render_reports(p: Prepared, player_id: int, dpi: int = 200, accent: str | None = None,
                   update_label: str | None = None, target_team: str | None = "Arsenal",
                   team_matches_path: Path | None = None) -> dict[str, bytes]:
    """Genera report 1 (profile), 2 (archetype) e 3 (scores): restituisce {nome_file: bytes_png}."""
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
        f3 = Path(tmp) / f"player_report_scores_{safe}_{player_id}.png"
        pr.make_report_scores(player_id, p.df_score, p.df_pct, p.df_pct_sim, p.comps, p.touches, len(p.df_pct), update, dpi, f3,
                              accent=accent, min_minutes=p.min_minutes)
        files = [f1, f2, f3]
        if target_team and int(p.df_score.loc[p.df_score["playerId"] == player_id, "teamId"].iloc[0]) != pr._resolve_team(target_team):
            f7 = Path(tmp) / f"player_report_transfer_{safe}_{player_id}.png"
            tm = pr._load_team_matches(team_matches_path)
            pr.make_report_transfer(player_id, p.df_score, p.df_pct, p.df_pct_sim, p.comps, p.touches, len(p.df_pct), update, dpi,
                                    f7, accent=accent, min_minutes=p.min_minutes, team=target_team, team_matches=tm)
            files.append(f7)
        for f in files:
            out[f.name] = f.read_bytes()
    return out
