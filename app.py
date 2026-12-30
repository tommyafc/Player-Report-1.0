"""Player report: interactive archetype and score blocks drawn natively in the app, ."""
import html

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import live_service as ls
import player_report as pr
import report_service as rs
from common import load_all

st.set_page_config(page_title="Player report", layout="wide")
st.markdown("""<style>
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stSidebar"], .main {
    background-color: #ffffff !important; color: #141414 !important; }
[data-testid="stMarkdownContainer"], label, p, h1, h2, h3, h4, span { color: #141414; }
</style>""", unsafe_allow_html=True)
st.markdown("""<div style="border-bottom:1px solid #d9d9d9;padding:4px 0 14px;margin-bottom:18px">
<div style="font-size:12px;letter-spacing:2.5px;color:#7a7a7a;font-weight:600">ONESTO ANALYST</div>
<div style="font-size:34px;font-weight:800;letter-spacing:-0.5px;line-height:1.15;color:#141414">Player Report</div>
<div style="font-size:14px;color:#5b5b5b;margin-top:2px">Scouting profiles, playing-style archetypes and performance scores · Top 5 European leagues 2026/27</div>
</div>""", unsafe_allow_html=True)

vs_all = st.toggle("Compare scores with all players (instead of same-role peers)", value=False, key="vs_all",
                   help="Off (default): each player is compared only with players of the same role (mean 50 per role). "
                        "On: T-scores are computed on all outfield players in the sample.")
by_role = not vs_all
prepared, _, update_label = load_all(by_role)
opts = rs.player_options(prepared).copy()
opts["league"] = [pr.team_league(t) or "?" for t in opts["teamId"]]

# ---- filtri a cascata
c1, c2, c3 = st.columns(3)
league = c1.selectbox("League", ["All"] + sorted(opts["league"].unique()), key="lv_league")
v = opts if league == "All" else opts[opts["league"] == league]
team = c2.selectbox("Team", ["All"] + sorted(v["team"].astype(str).unique()), key="lv_team")
v = v if team == "All" else v[v["team"].astype(str) == team]
role = c3.selectbox("Role", ["All"] + sorted(v["role"].unique()), key="lv_role")
view = v if role == "All" else v[v["role"] == role]
label = st.selectbox("Player (type to search)", view["label"].tolist(), index=None, placeholder="Name, team or role…", key="lv_player")
if label is None:
    st.stop()
pid = int(view[view["label"] == label].iloc[0]["playerId"])


@st.cache_data(show_spinner="Building the report…")
def _data(_prepared, player_id: int, key: str):
    return ls.player_header(_prepared, player_id), ls.score_blocks(_prepared, player_id), ls.archetype_data(_prepared, player_id)


# data cache built by an older version of the code: clear it and reload (once)
if any(c not in prepared.df_score.columns for c in pr.SCORE_COLS) and not st.session_state.get("lv_cleared"):
    st.session_state["lv_cleared"] = True
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()

try:
    hdr, blk, arc = _data(prepared, pid, f"{update_label}|{by_role}")
except Exception as exc:  # noqa: BLE001
    st.error(f"Error while building the report: {type(exc).__name__}: {exc}")
    with st.expander("Details", expanded=True):
        st.write("player_report.py in use:", getattr(pr, "__file__", "?"))
        st.write("SCORE_COLS in the code:", list(pr.SCORE_COLS))
        st.write("Score columns in the loaded data:", [c for c in prepared.df_score.columns if isinstance(c, str) and c.startswith("score")])
        st.write("df_score rows/columns:", prepared.df_score.shape)
    if st.button("Clear cache and retry"):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    st.stop()
ACC, SOFT, ON = hdr["accent"], hdr["accent_soft"], hdr["on_accent"]


def _rgba(c, a):
    c = c.lstrip("#")
    return f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},{a})"


def _mixc(c, t):
    """mescola il colore con il bianco (t = quota di bianco)"""
    c = c.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(x + (255 - x) * t) for x in (r, g, b))


# ---- testata
h1, h2 = st.columns([1, 5])
if hdr["logo"] is not None:
    h1.image((hdr["logo"] * 255).astype("uint8") if hdr["logo"].dtype != "uint8" else hdr["logo"], width=90)
bits = [x for x in (hdr["nationality"], f'{hdr["age"]} y/o' if hdr["age"] else "", hdr["team_name"], hdr["league"],
                    f'Start {hdr["starts"]}({hdr["subs"]})' if hdr["starts"] is not None else "", f'{hdr["minutes"]} min') if x]
h2.markdown(f"## {hdr['name']}  <span style='background:{ACC};color:{ON};padding:2px 10px;border-radius:8px;font-size:0.6em;"
            f"vertical-align:middle'>{hdr['role'].upper()}</span>", unsafe_allow_html=True)
h2.caption("  ·  ".join(bits) + f"   |   {hdr['position']}")

tab_blk, tab_arch, tab_sc = st.tabs(["Scores", "Archetype", "Scatter plot"])

# =====================================================================  ARCHETIPO
with tab_arch:
    left, right = st.columns([3, 2])
    pts = arc["points"]

    with left:
        st.subheader(f"Player map · {arc['role']}")
        mode = st.radio("View", ["Zoom on his archetype", "Whole role"], horizontal=True, key="lv_map")
        fig = go.Figure()
        others = pts[~pts["in_mine"]]
        if mode == "Whole role":
            fig.add_trace(go.Scatter(x=others["x"], y=others["y"], mode="markers", name="other archetypes",
                                     marker=dict(size=7, color="#9a9a9a", opacity=0.5, line=dict(width=0.5, color="white")),
                                     customdata=np.c_[others["name"], others["team"], others["archetype"]],
                                     hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>"))
        else:
            fig.add_trace(go.Scatter(x=others["x"], y=others["y"], mode="markers", name="other archetypes", showlegend=True,
                                     marker=dict(size=6, color="#9a9a9a", opacity=0.35),
                                     customdata=np.c_[others["name"], others["team"], others["archetype"]],
                                     hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>"))
        if arc["hull"] is not None:
            hx = np.append(arc["hull"][:, 0], arc["hull"][0, 0]); hy = np.append(arc["hull"][:, 1], arc["hull"][0, 1])
            fig.add_trace(go.Scatter(x=hx, y=hy, mode="lines", fill="toself", fillcolor=_rgba(ACC, 0.14), line=dict(color=ACC, width=1.2, dash="dash"),
                                     hoverinfo="skip", showlegend=False))
        mine = pts[pts["in_mine"] & ~pts["is_me"]]
        lab = mine[mine["labelled"]]
        fig.add_trace(go.Scatter(x=mine["x"], y=mine["y"], mode="markers", name=arc["my_name"],
                                 marker=dict(size=9, color=ACC, line=dict(width=0.8, color="white")),
                                 customdata=np.c_[mine["name"], mine["team"], mine["archetype"]],
                                 hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>"))
        if mode == "Zoom on his archetype":
            fig.add_trace(go.Scatter(x=lab["x"], y=lab["y"], mode="text", text=[pr._short_name(n) for n in lab["name"]],
                                     textposition="top right", textfont=dict(size=9, color="#222"), hoverinfo="skip", showlegend=False))
        me = pts[pts["is_me"]].iloc[0]
        fig.add_trace(go.Scatter(x=[me["x"]], y=[me["y"]], mode="markers+text", text=[me["name"]], textposition="top right",
                                 textfont=dict(size=13, color="#141414"), name=me["name"],
                                 marker=dict(size=18, color=ACC, line=dict(width=2, color="#141414")),
                                 hovertemplate=f"<b>{me['name']}</b><br>{me['team']}<br>{me['archetype']}<extra></extra>"))
        cx = [c for c in arc["centroids"]]
        for i, (nm, x, y) in enumerate(cx):
            mine_c = nm == arc["my_name"]
            if mine_c:
                fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", marker=dict(symbol="x", size=11, color=ACC, line=dict(width=2, color=ACC)),
                                         hoverinfo="skip", showlegend=False))
            elif mode == "Whole role":
                fig.add_annotation(x=x, y=y, text=nm, showarrow=False, font=dict(size=11, color="#555"), bgcolor="rgba(255,255,255,0.75)")
        if mode == "Zoom on his archetype":
            allp = pts[pts["in_mine"]]
            mx, my = max(np.ptp(allp["x"]), 0.5) * 0.14, max(np.ptp(allp["y"]), 0.5) * 0.14
            fig.update_xaxes(range=[allp["x"].min() - mx, allp["x"].max() + mx])
            fig.update_yaxes(range=[allp["y"].min() - my, allp["y"].max() + my])
        fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white", paper_bgcolor="white",
                          legend=dict(orientation="h", y=1.05, x=0), dragmode="pan")
        fig.update_xaxes(showticklabels=False, showgrid=True, gridcolor="#e9e9e9", zeroline=False, title=None)
        fig.update_yaxes(showticklabels=False, showgrid=True, gridcolor="#e9e9e9", zeroline=False, title=None)
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
        st.caption(f"PCA map per 100 touches (variance explained: {arc['evr']:.0%}). Hover over the points; zoom with the mouse wheel.")

    with right:
        st.subheader("Archetype fit")
        for m in arc["membership"]:
            col = ACC if m["mine"] else _mixc(ACC, 0.55)
            name = html.escape(m["name"])
            st.markdown(
                f"<div style='margin:6px 0 12px'><div style='display:flex;justify-content:space-between;font-size:15px;"
                f"font-weight:{700 if m['mine'] else 400}'><span>{name}</span><span style='font-weight:800'>{m['pct'] * 100:.0f}%</span></div>"
                f"<div style='background:#ececec;border-radius:6px;height:12px;margin-top:4px'>"
                f"<div style='width:{m['pct'] * 100:.1f}%;background:{col};height:12px;border-radius:6px'></div></div></div>",
                unsafe_allow_html=True)
        st.subheader("Archetype profile")
        st.markdown(f"<div style='color:{ACC};font-weight:700;font-size:1.15rem'>{html.escape(arc['my_name'])}</div>", unsafe_allow_html=True)
        st.write(arc["desc"] or f"Players grouped by similarity of playing style among {arc['role'].lower()}s.")
        st.caption(f"{arc['n_in']} of {arc['n_role']} {arc['role'].lower()}s belong to this archetype")

    st.subheader("Most similar players")
    if not arc["similar"]:
        st.info("No similar players available.")
    cols = st.columns(max(len(arc["similar"]), 1))
    theta = arc["score_labels"] + arc["score_labels"][:1]
    highs = np.array(arc["highs"])
    me_r = list(np.array(arc["scores"]) / highs * 100)
    for col, s in zip(cols, arc["similar"]):
        with col:
            lc, tc = st.columns([1, 5])
            logo = pr.load_team_logo(s["teamId"])
            if logo is not None:
                lc.image(logo, width=44)
            tc.markdown(f"**{s['name']}** · Similarity {s['similarity']:.0f}%")
            tc.caption(s["team"])
            r2 = list(np.array(s["scores"]) / highs * 100)
            scol = pr.dominant_color(logo, "#2b2b2b") if logo is not None else "#2b2b2b"
            if pr._same_color(scol, ACC):          # compagni di squadra: stesso colore del giocatore -> uso uno scuro
                scol = "#2b2b2b"
            f = go.Figure()
            f.add_trace(go.Scatterpolar(r=r2 + r2[:1], theta=theta, name=s["name"], fill="toself", fillcolor=_rgba(scol, 0.20),
                                        line=dict(color=scol, width=1.8), customdata=s["scores"] + s["scores"][:1],
                                        hovertemplate="%{theta}: %{customdata:.0f}<extra>" + html.escape(s["name"]) + "</extra>"))
            f.add_trace(go.Scatterpolar(r=me_r + me_r[:1], theta=theta, name=hdr["name"], fill="toself", fillcolor=_rgba(ACC, 0.22),
                                        line=dict(color=ACC, width=2), customdata=arc["scores"] + arc["scores"][:1],
                                        hovertemplate="%{theta}: %{customdata:.0f}<extra>" + html.escape(hdr["name"]) + "</extra>"))
            f.update_layout(height=340, margin=dict(l=62, r=62, t=24, b=24), showlegend=False,
                            polar=dict(radialaxis=dict(visible=False, range=[0, 100]), angularaxis=dict(tickfont=dict(size=8.5))))
            st.plotly_chart(f, use_container_width=True, config={"displaylogo": False})

# =====================================================================  BLOCCHI
with tab_blk:
    lo, hi = blk["bar_lo"], blk["bar_hi"]

    def frac(t):
        return float(np.clip((t - lo) / (hi - lo), 0, 1)) * 100

    CSS = f"""
<style>
.sb-card{{background:#fff;border:1px solid #ececec;border-radius:12px;padding:10px 12px 8px;margin-bottom:14px}}
.sb-h{{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #d2d2d2;padding:2px 2px 7px;margin-bottom:2px}}
.sb-t{{font-weight:800;letter-spacing:.3px;font-size:15px}} .sb-t:before{{content:"■";color:{ACC};font-size:11px;margin-right:8px;vertical-align:1px}}
.sb-b{{background:{ACC};color:{ON};font-weight:800;border-radius:9px;padding:1px 9px;font-size:15px}}
.sb-r{{display:grid;grid-template-columns:minmax(0,1fr) 58px 34% 40px;align-items:center;gap:6px;padding:3px 4px;font-size:13px}}
.sb-r.a{{background:#f1f1f1;font-weight:700}} .sb-r.c{{color:#5b5b5b;padding-left:20px;font-size:12.5px}}
.sb-raw{{text-align:right;color:#5b5b5b;font-weight:400;font-size:12px}}
.sb-bar{{position:relative;height:10px;background:#e3e3e3;border-radius:2px}} .sb-r.c .sb-bar{{height:7px;background:#ececec}}
.sb-fill{{position:absolute;left:0;top:0;bottom:0;background:{ACC};border-radius:2px}} .sb-r.c .sb-fill{{background:{_mixc(ACC, .45)}}}
.sb-mid{{position:absolute;top:-2px;bottom:-2px;width:1px;background:#8a8a8a}}
.sb-n{{text-align:right;font-weight:800}} .sb-r.c .sb-n{{font-weight:500}}
.sb-inv{{color:#141414;font-weight:800;margin-left:4px}}
.sb-note{{color:#7a7a7a;font-size:11.5px}}
</style>"""
    st.markdown(CSS, unsafe_allow_html=True)
    st.info("T-scores vs same-role peers (mean 50 per role)." if by_role else "T-scores vs all outfield players in the sample.")
    st.caption("Values left of the bars: per 90 minutes · * defensive actions possession-adjusted · bars: same scale for all, "
               "T-score average = 50 (middle line) · − after the bar = inverted metric (fewer is better).")

    def card(b):
        rows = []
        for r in b["rows"]:
            cls = "a" if r["level"] == "a" else "c"
            raw = html.escape(r["raw"]) if r["raw"] else ""
            inv = '<span class="sb-inv">−</span>' if r["inv"] else ""
            rows.append(f'<div class="sb-r {cls}"><div>{html.escape(r["label"])}</div><div class="sb-raw">{raw}</div>'
                        f'<div class="sb-bar" title="T-score {r["t"]:.1f}"><div class="sb-fill" style="width:{frac(r["t"]):.1f}%"></div>'
                        f'<div class="sb-mid" style="left:{frac(50):.1f}%"></div></div><div class="sb-n">{r["t"]:.0f}{inv}</div></div>')
        return (f'<div class="sb-card"><div class="sb-h"><span class="sb-t">{html.escape(b["title"].upper())}</span>'
                f'<span class="sb-b">{b["score"]:.0f}</span></div>{"".join(rows)}</div>')

    blocks = blk["blocks"]
    weights = [len(b["rows"]) + 2.3 for b in blocks]
    best = min(range(3, len(blocks) - 2), key=lambda k: abs(sum(weights[:k]) - sum(weights[k:])))
    cl, cr = st.columns(2)
    cl.markdown("".join(card(b) for b in blocks[:best]), unsafe_allow_html=True)
    cr.markdown("".join(card(b) for b in blocks[best:]), unsafe_allow_html=True)


# =====================================================================  SCATTER PLOT
@st.cache_data(show_spinner="Preparing the scatter data…")
def _scatter(_prepared, key: str):
    return ls.scatter_data(_prepared)


with tab_sc:
    tbl, sopts, dfs = _scatter(prepared, f"{update_label}|{by_role}")
    st.caption("Pick any global score, intermediate metric or single metric for each axis (T-scores, "
               + ("vs same-role peers" if by_role else "vs all outfield players") + "; 50 = average).")
    lv_pick = st.multiselect("Metric levels available in the menus", list(sopts), default=list(sopts), key="sc_levels")
    avail = {lab: col for lv in lv_pick for lab, col in sopts[lv].items()}
    labels = list(avail)
    if not labels:
        st.info("Select at least one metric level.")
        st.stop()
    a1, a2 = st.columns(2)
    d_x = labels.index("Passing") if "Passing" in labels else 0
    d_y = labels.index("Progression") if "Progression" in labels else min(1, len(labels) - 1)
    xl = a1.selectbox("X axis", labels, index=d_x, key="sc_x")
    yl = a2.selectbox("Y axis", labels, index=d_y, key="sc_y")

    f1, f2, f3, f4 = st.columns(4)
    roles_all = sorted(tbl["role"].unique())
    roles = f1.multiselect("Roles", roles_all, default=[hdr["role"]] if hdr["role"] in roles_all else roles_all, key="sc_roles")
    leagues_all = sorted(tbl["league"].unique())
    leagues = f2.multiselect("Leagues", leagues_all, default=leagues_all, key="sc_leagues")
    min_min = f3.slider("Minimum minutes", 0, int(tbl["minuti_totali"].max()), 0, 50, key="sc_min")
    colour_by = f4.selectbox("Colour by", ["None", "Role", "League"], key="sc_col")
    n_lab = st.slider("Label the N most extreme players", 0, 40, 12, key="sc_nlab")

    d = tbl.copy()
    d["x"] = dfs[avail[xl]].to_numpy(dtype=float)
    d["y"] = dfs[avail[yl]].to_numpy(dtype=float)
    me_row = d[d["playerId"] == pid].iloc[0]
    d = d[d["role"].isin(roles) & d["league"].isin(leagues) & (d["minuti_totali"] >= min_min) & (d["playerId"] != pid)]

    fig_s = go.Figure()
    hover = "<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}<br>" + xl + ": %{x:.0f}<br>" + yl + ": %{y:.0f}<extra></extra>"
    if colour_by == "None" or d.empty:
        groups = [("Players", d, "#9a9a9a")]
    else:
        pal = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#bcbd22", "#e377c2", "#7f7f7f"]
        key_col = "role" if colour_by == "Role" else "league"
        groups = [(g, d[d[key_col] == g], pal[i % len(pal)]) for i, g in enumerate(sorted(d[key_col].unique()))]
    for name, g, colr in groups:
        fig_s.add_trace(go.Scatter(x=g["x"], y=g["y"], mode="markers", name=name, showlegend=colour_by != "None",
                                   marker=dict(size=7, color=colr, opacity=0.55 if colour_by == "None" else 0.7,
                                               line=dict(width=0.5, color="white")),
                                   customdata=np.c_[g["name"], g["team"], g["role"]], hovertemplate=hover))
    if n_lab and not d.empty:
        dist = np.hypot(d["x"] - 50, d["y"] - 50)
        lab_d = d.loc[dist.sort_values(ascending=False).index[:n_lab]]
        fig_s.add_trace(go.Scatter(x=lab_d["x"], y=lab_d["y"], mode="text", text=[pr._short_name(n) for n in lab_d["name"]],
                                   textposition="top center", textfont=dict(size=9, color="#222"), hoverinfo="skip", showlegend=False))
    fig_s.add_trace(go.Scatter(x=[me_row["x"]], y=[me_row["y"]], mode="markers+text", text=[hdr["name"]], textposition="top center",
                               textfont=dict(size=13, color="#141414"), name=hdr["name"],
                               marker=dict(size=17, color=ACC, line=dict(width=2, color="#141414")),
                               hovertemplate=f"<b>{html.escape(hdr['name'])}</b><br>{xl}: {me_row['x']:.0f}<br>{yl}: {me_row['y']:.0f}<extra></extra>"))
    fig_s.add_vline(x=50, line=dict(color="#8a8a8a", width=1, dash="dash"))
    fig_s.add_hline(y=50, line=dict(color="#8a8a8a", width=1, dash="dash"))
    fig_s.update_layout(height=640, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white", paper_bgcolor="white",
                        legend=dict(orientation="h", y=1.04, x=0), dragmode="pan")
    fig_s.update_xaxes(title=xl, showgrid=True, gridcolor="#ececec", zeroline=False)
    fig_s.update_yaxes(title=yl, showgrid=True, gridcolor="#ececec", zeroline=False)
    st.plotly_chart(fig_s, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
    st.caption(f"{len(d)} players shown. {hdr['name']} is always plotted. Hover for details; scroll to zoom, drag to pan.")
