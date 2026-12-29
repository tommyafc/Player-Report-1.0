"""Player report: interactive archetype and score blocks drawn natively in the app, plus downloadable image reports."""
import html
import io
import zipfile

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import live_service as ls
import player_report as pr
import report_service as rs
from common import find_data, load_all

st.set_page_config(page_title="Player report", page_icon="⚽", layout="wide")
st.markdown("""<style>
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stSidebar"], .main {
    background-color: #ffffff !important; color: #141414 !important; }
[data-testid="stMarkdownContainer"], label, p, h1, h2, h3, h4, span { color: #141414; }
</style>""", unsafe_allow_html=True)
st.title("⚽ Player report")
st.caption("Top 5 leagues · archetype, score blocks and downloadable image reports for every player.")

by_role = st.toggle("Compare scores with same-role peers only", value=False, key="by_role",
                    help="Off: T-scores are computed on all players in the sample. On: each player is compared only with players of the same role (mean 50 per role).")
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

tab_arch, tab_blk, tab_img = st.tabs(["Archetype", "Score blocks", "Image reports"])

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
            st.markdown(f"**{m['name']}**" if m["mine"] else m["name"])
            st.progress(float(m["pct"]), text=f"{m['pct'] * 100:.0f}%")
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
            f = go.Figure()
            f.add_trace(go.Scatterpolar(r=r2 + r2[:1], theta=theta, name=s["name"], fill="toself", fillcolor="rgba(43,43,43,0.15)",
                                        line=dict(color="#2b2b2b", width=1.5), customdata=s["scores"] + s["scores"][:1],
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
    if by_role:
        st.info("Same-role mode: T-scores are computed only among players of the same role (mean 50 per role).")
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

# =====================================================================  IMAGE REPORTS
with tab_img:
    st.caption("PNG reports: 1 profile, 2 archetype, 3 scores, 7 transfer fit (not shown if the player already plays for the chosen team).")
    o1, o2, o3 = st.columns(3)
    dpi = o1.slider("Resolution (dpi)", 100, 600, 200, 50, help="Higher = larger image, slower")
    all_teams = sorted(pr.TEAM_NAMES.values())
    target_team = o2.selectbox("Transfer fit: destination team", all_teams, index=all_teams.index("Arsenal"))
    use_accent = o3.checkbox("Manual main colour (default: from the team logo)")
    accent = o3.color_picker("Colour", "#e21a2c") if use_accent else None
    if st.button("Generate image reports", type="primary"):
        with st.spinner(f"Generating the reports of {hdr['name']}…"):
            try:
                st.session_state["img_result"] = (pid, by_role, rs.render_reports(
                    prepared, pid, dpi=dpi, accent=accent, update_label=update_label, target_team=target_team,
                    team_matches_path=find_data("team_matches.csv")))
            except SystemExit as exc:
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Generation error: {type(exc).__name__}: {exc}")
    res = st.session_state.get("img_result")
    if res and res[0] == pid and res[1] == by_role:
        images = res[2]
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for n, b in images.items():
                z.writestr(n, b)
        st.download_button("⬇️ Download all (zip)", buf.getvalue(), file_name=f"reports_{pid}.zip", mime="application/zip")
        names = ["Profile", "Archetype", "Scores", "Transfer fit"][:len(images)]
        for tab, (n, nm) in zip(st.tabs(names), zip(images, names)):
            with tab:
                st.image(images[n], use_container_width=True)
                st.download_button("⬇️ Download PNG", images[n], file_name=n, mime="image/png", key=f"dl_{n}")
