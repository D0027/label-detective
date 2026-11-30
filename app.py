"""
Label Detective
===============
Find wrongly labelled examples automatically (confident learning), see the evidence,
and run the detector on your own data.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Label Detective", page_icon="🕵️", layout="wide", initial_sidebar_state="expanded")

from labdet import core  # noqa: E402

ART = Path(__file__).resolve().parent / "artifacts"
REQUIRED = ["config.json", "results.json", "train_scored.csv", "noise_experiment.csv", "cleaning_effect.csv", "precision_at_k.csv", "confident_joint.csv"]
GOLD, TEAL, RED, VIO, BLUE, GREY, INK, MUTED = "#F5C518", "#2DD4BF", "#FF6B6B", "#A78BFA", "#60A5FA", "#8B95A9", "#E8ECF4", "#8B95A9"
LCOL = {"negative": RED, "neutral": GREY, "positive": TEAL}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700;9..144,800&family=Inter:wght@400;500;600;700&display=swap');
@property --ang{syntax:'<angle>';inherits:false;initial-value:0deg}
@property --ta{syntax:'<integer>';inherits:false;initial-value:0}
@property --tb{syntax:'<integer>';inherits:false;initial-value:0}
:root{--gold:#F5C518;--teal:#2DD4BF;--red:#FF6B6B;--vio:#A78BFA;--ink:#EEF1F8;--mute:#8B95A9;--glass:rgba(255,255,255,.04);--line:rgba(255,255,255,.09);--ease:cubic-bezier(.2,.8,.2,1)}
.stApp{font-family:'Inter',system-ui,sans-serif;color:var(--ink);background:#07090F}
.stApp::before{content:"";position:fixed;inset:-25%;z-index:0;pointer-events:none;filter:blur(50px);
 background:radial-gradient(520px 420px at 12% 8%,rgba(245,197,24,.13),transparent 70%),radial-gradient(560px 460px at 90% 6%,rgba(167,139,250,.12),transparent 70%),radial-gradient(640px 520px at 50% 105%,rgba(45,212,191,.10),transparent 70%);animation:haze 26s ease-in-out infinite alternate}
.stApp::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.05;mix-blend-mode:overlay;
 background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>")}
@keyframes haze{to{transform:translate3d(4%,3%,0) scale(1.08)}}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.block-container{position:relative;z-index:1;padding-top:1.2rem;padding-bottom:3rem;max-width:1280px}
section[data-testid="stSidebar"]{z-index:2;background:linear-gradient(180deg,rgba(14,18,32,.94),rgba(8,10,18,.97));border-right:1px solid var(--line)}
::selection{background:rgba(245,197,24,.35)}
h1,h2,h3,h4{letter-spacing:-.015em}
div[data-testid="stElementContainer"]{animation:rise .6s var(--ease) both}
@keyframes rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes pop{0%{opacity:0;transform:scale(.94)}60%{transform:scale(1.02)}100%{opacity:1;transform:none}}
.hero{position:relative;overflow:hidden;padding:38px 36px 32px;border-radius:26px;margin-bottom:12px;isolation:isolate;
 background:linear-gradient(135deg,rgba(245,197,24,.10),rgba(167,139,250,.07) 55%,rgba(45,212,191,.08)),rgba(10,13,24,.74);box-shadow:0 30px 80px rgba(0,0,0,.5)}
.hero::before{content:"";position:absolute;inset:0;border-radius:inherit;padding:1.5px;z-index:2;pointer-events:none;
 background:conic-gradient(from var(--ang),transparent 0 62%,var(--gold),var(--vio),var(--teal),transparent);
 -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;mask:linear-gradient(#000 0 0) content-box exclude,linear-gradient(#000 0 0);animation:spin 7s linear infinite}
@keyframes spin{to{--ang:360deg}}
.hero .scan{position:absolute;left:0;right:0;height:90px;z-index:0;pointer-events:none;top:-90px;background:linear-gradient(180deg,transparent,rgba(245,197,24,.10),transparent);animation:scan 5s linear infinite}
@keyframes scan{to{top:110%}}
.hero .eyebrow{position:relative;z-index:3;font-size:.82rem;color:var(--gold);font-weight:600;letter-spacing:.04em}
.hero h1{position:relative;z-index:3;margin:.3rem 0 .5rem;font-family:'Fraunces',Georgia,serif;font-weight:800;font-size:clamp(2rem,4.4vw,3.1rem);line-height:1.05;color:#fff}
.hero p{position:relative;z-index:3;margin:0;color:#B9C2D6;font-size:1.04rem;max-width:760px;line-height:1.6}
.hero:after{content:"🕵️";position:absolute;right:30px;top:18px;font-size:112px;opacity:.07;z-index:1;animation:bob 7s ease-in-out infinite}
@keyframes bob{50%{transform:translateY(-8px) rotate(-6deg)}}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:12px 0 14px}
.kpi,.card{position:relative;padding:16px 18px;border-radius:18px;background:var(--glass);border:1px solid var(--line);backdrop-filter:blur(8px);transition:transform .35s var(--ease),border-color .35s,box-shadow .35s}
.kpi:hover,.card:hover{transform:translateY(-4px);border-color:rgba(255,255,255,.22);box-shadow:0 14px 40px rgba(0,0,0,.4)}
.kpi .v{font-size:1.8rem;font-weight:700;color:#fff;line-height:1.15;font-variant-numeric:tabular-nums}
.kpi .l{font-size:.82rem;color:var(--mute);font-weight:500;margin-top:3px}
.kpi .s{font-size:.8rem;margin-top:3px;font-weight:600;color:var(--gold)}
.kpi.warn .v{color:var(--gold)}.kpi.good .v{color:var(--teal)}
.cu{display:inline-block;animation:cu 1.7s .25s var(--ease) both;counter-reset:a var(--ta) b var(--tb)}
.cu0::before{content:counter(a) var(--suf)}.cu1::before{content:counter(a) "." counter(b) var(--suf)}
@keyframes cu{from{--ta:0;--tb:0}}
.card h4{margin:0 0 6px;font-size:1rem;font-weight:700}
.card p,.card li{color:#B9C2D6;font-size:.93rem;line-height:1.6}
.muted{color:var(--mute);font-size:.85rem}
.marq{overflow:hidden;margin:0 0 16px;-webkit-mask-image:linear-gradient(90deg,transparent,#000 7%,#000 93%,transparent);mask-image:linear-gradient(90deg,transparent,#000 7%,#000 93%,transparent)}
.marq .tr{display:flex;gap:10px;width:max-content;animation:marq 80s linear infinite}.marq:hover .tr{animation-play-state:paused}
.marq .it{display:flex;align-items:center;gap:8px;padding:7px 14px;border-radius:999px;font-size:.82rem;color:#C9D1E2;background:var(--glass);border:1px solid var(--line);white-space:nowrap}
.marq .it i{width:8px;height:8px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor}
@keyframes marq{to{transform:translateX(-50%)}}
.case{position:relative;padding:20px 22px;border-radius:20px;background:linear-gradient(135deg,rgba(245,197,24,.07),rgba(255,255,255,.02));border:1px solid rgba(245,197,24,.28);animation:pop .5s var(--ease) both}
.case::before{content:"CASE FILE";position:absolute;top:-10px;left:18px;padding:2px 10px;border-radius:6px;background:var(--gold);color:#1a1403;font-size:.68rem;font-weight:800;letter-spacing:.12em}
.case .tw{font-size:1.08rem;line-height:1.6;color:#fff;margin:6px 0 12px;font-family:'Fraunces',Georgia,serif}
.chip{display:inline-block;padding:4px 12px;border-radius:999px;font-size:.78rem;font-weight:600;margin:4px 6px 0 0;border:1px solid rgba(255,255,255,.14);background:rgba(255,255,255,.05);color:#D5DBE8}
.chip.g{color:var(--teal);border-color:rgba(45,212,191,.45);background:rgba(45,212,191,.10)}
.chip.r{color:var(--red);border-color:rgba(255,107,107,.45);background:rgba(255,107,107,.10)}
.chip.y{color:var(--gold);border-color:rgba(245,197,24,.45);background:rgba(245,197,24,.10)}
.pr{display:grid;grid-template-columns:86px 1fr 44px;gap:10px;align-items:center;font-size:.86rem;margin:6px 0;color:#C9D1E2}.pr b{text-align:right;font-variant-numeric:tabular-nums}
.meter{height:7px;border-radius:99px;background:rgba(255,255,255,.08);overflow:hidden}.meter i{display:block;height:100%;border-radius:inherit;transform-origin:left;animation:grow .9s var(--ease) both}
@keyframes grow{from{transform:scaleX(0)}}
.flow{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0 14px}
.step{flex:1 1 150px;padding:14px;border-radius:14px;background:var(--glass);border:1px solid var(--line);transition:transform .3s var(--ease),border-color .3s}
.step:hover{transform:translateY(-4px);border-color:rgba(245,197,24,.5)}.step b{display:block;color:var(--gold);font-size:.82rem;margin-bottom:4px}.step span{color:#C5CCDB;font-size:.88rem}
div[data-baseweb="tab-list"]{gap:4px;padding:6px;border-radius:16px;background:var(--glass);border:1px solid var(--line);overflow-x:auto}
div[data-baseweb="tab-border"],div[data-baseweb="tab-highlight"]{display:none}
button[data-baseweb="tab"]{border-radius:11px;padding:9px 15px;font-weight:600;color:var(--mute);transition:all .25s var(--ease)}
button[data-baseweb="tab"]:hover{color:#fff;background:rgba(255,255,255,.06)}
button[data-baseweb="tab"][aria-selected="true"]{color:#1a1403;background:linear-gradient(135deg,#FDE68A,var(--gold));box-shadow:0 6px 20px rgba(245,197,24,.3)}
div[data-baseweb="tab-panel"]{animation:rise .5s var(--ease) both}
.stButton>button{position:relative;overflow:hidden;border-radius:12px;font-weight:600;border:1px solid var(--line);background:var(--glass);transition:transform .25s var(--ease),border-color .25s,box-shadow .25s}
.stButton>button:hover{border-color:var(--gold);color:var(--gold);transform:translateY(-2px);box-shadow:0 10px 26px rgba(245,197,24,.15)}
button[kind="primary"]{background:linear-gradient(120deg,#FDE68A,var(--gold),#F59E0B,var(--gold))!important;background-size:250% 100%!important;color:#1a1403!important;border:0!important;animation:sheen 6s linear infinite}
@keyframes sheen{to{background-position:250% 0}}
div[data-testid="stMetric"]{padding:14px 16px;border-radius:16px;background:var(--glass);border:1px solid var(--line)}
.stPlotlyChart{border-radius:18px;background:rgba(255,255,255,.02);border:1px solid var(--line);padding:6px}
div[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;border:1px solid var(--line)}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.001s!important;animation-iteration-count:1!important;transition-duration:.001s!important}}
@media (max-width:640px){.hero{padding:30px 20px}.hero:after{display:none}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def h(s: str) -> str:
    return " ".join(line.strip() for line in s.splitlines() if line.strip())


def md(s: str) -> None:
    st.markdown(h(s), unsafe_allow_html=True)


def count_up(value: float, decimals: int = 0, suffix: str = "") -> str:
    d = max(0, min(1, decimals))
    ip, fp = divmod(int(round(float(value) * 10 ** d)), 10 ** d)
    return (f'<span class="cu cu{d}" role="text" aria-label="{html.escape(f"{float(value):.{d}f}{suffix}")}" '
            f'style="--ta:{ip};--tb:{fp};--suf:\'{html.escape(suffix)}\'"></span>')


def marquee(items: list[tuple[str, str]]) -> str:
    row = "".join(f'<span class="it"><i style="color:{c}"></i>{html.escape(t)}</span>' for t, c in items)
    return f'<div class="marq"><div class="tr">{row}{row}</div></div>'


def style_fig(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(template="plotly_dark", height=height, showlegend=legend, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, system-ui, sans-serif", color=INK, size=13), margin=dict(l=10, r=10, t=48, b=10),
                      hoverlabel=dict(bgcolor="#121A2B", font_size=13), legend=dict(orientation="h", y=1.14, x=0),
                      transition=dict(duration=500, easing="cubic-in-out"))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    return fig


def show_fig(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


# ──────────────────────────────────────────────────────────────────────────────
# Boot
# ──────────────────────────────────────────────────────────────────────────────
missing = [f for f in REQUIRED if not (ART / f).exists()]
if missing:
    st.error("Some files from the Kaggle notebook are missing in the `artifacts/` folder.")
    st.markdown("Unzip **label_detective_artifacts.zip** (from your Kaggle notebook output) into `artifacts/` and restart. Missing files:")
    st.code("\n".join(missing))
    st.stop()


@st.cache_data(show_spinner=False)
def read_csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(ART / name, **kw)


@st.cache_data(show_spinner=False)
def read_json(name: str) -> dict:
    return json.loads((ART / name).read_text())


CFG, RES = read_json("config.json"), read_json("results.json")
LABELS = CFG["labels"]
TS = read_csv("train_scored.csv")
TS["issue"] = TS["issue"].astype(bool)
NOISE, CLEAN, PAK, CJ = read_csv("noise_experiment.csv"), read_csv("cleaning_effect.csv"), read_csv("precision_at_k.csv"), read_csv("confident_joint.csv", index_col=0)
NOISE = NOISE.rename(columns={NOISE.columns[0]: "noise"})
CLEAN = CLEAN.rename(columns={CLEAN.columns[0]: "variant"})
boot = RES["bootstrap_vs_baseline_trusted"]["remove flagged"]
ratio = RES["flag_rate_low_agree"] / max(RES["flag_rate_unanimous"], 1e-9)
r10 = NOISE.iloc[0]

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar & header
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    md("""<div style="display:flex;align-items:center;gap:10px;margin:2px 0 14px"><div style="font-size:30px">🕵️</div>
        <div><div style="font-weight:800;font-size:1.15rem;line-height:1.1;font-family:Fraunces,Georgia,serif">Label Detective</div>
        <div class="muted">data-centric AI</div></div></div>""")
    st.markdown("#### How to use")
    st.markdown("1. Browse the **Case Files**\n2. **Break the labels** and watch the detective catch them\n3. Upload **your own CSV**\n4. Read the **Evidence** — including where it did *not* help")
    st.markdown("#### Dataset")
    md(f"""<span class="chip y">{CFG['n_train']:,} training tweets</span><span class="chip">{CFG['n_flagged']:,} flagged</span>""")
    st.caption("[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) · CC BY-NC-SA 4.0")
    st.markdown("---")
    st.caption("Built with scikit-learn · Streamlit · Plotly")

md("""<div class="hero"><div class="scan"></div>
    <div class="eyebrow">Data-centric AI · Label noise · Confident learning</div>
    <h1>Label Detective</h1>
    <p>Real datasets contain wrong labels that quietly hurt every model. This detective finds them automatically — and tells you
    honestly when cleaning them helps, and when it doesn't.</p></div>""")
sgn = f"{boot['diff'] * 100:+.1f}".replace("-", "−")
md(f"""<div class="kpis">
    <div class="kpi warn"><div class="v">{count_up(RES['flagged_pct'], 1, '%')}</div><div class="l">of training labels flagged as suspicious</div><div class="s">{CFG['n_flagged']:,} of {CFG['n_train']:,} tweets</div></div>
    <div class="kpi good"><div class="v">{count_up(ratio, 1, '×')}</div><div class="l">likelier to be flagged when human annotators disagreed</div><div class="s">{RES['flag_rate_low_agree']:.1f}% vs {RES['flag_rate_unanimous']:.1f}% · AUROC {RES['agreement_auroc']:.2f}</div></div>
    <div class="kpi good"><div class="v">{count_up(r10['recall'] * 100, 1, '%')}</div><div class="l">of deliberately wrong labels caught (10% noise)</div><div class="s">precision {r10['precision']:.2f} · cleaning recovers accuracy at ≥ 20% noise</div></div>
    <div class="kpi warn"><div class="v">{sgn} pts</div><div class="l">real-data accuracy after removing flagged labels</div><div class="s">95% CI {boot['lo'] * 100:+.1f} … {boot['hi'] * 100:+.1f} · no gain on this dataset</div></div></div>""")
top = TS[TS.issue].sort_values("margin", ascending=False).head(14)
md(marquee([(f"{r.label_name} → {r.suggested_label} · “{core.clean_text(r.text_raw)[:70]}”", LCOL.get(r.suggested_label, GOLD)) for r in top.itertuples()]))

tabs = st.tabs(["🗂️ Case Files", "🧪 Try it yourself", "📊 Evidence", "🧠 How it works"])


def prob_html(p: dict[str, float], given: str, sugg: str) -> str:
    return "".join(f'<div class="pr"><span>{html.escape(k)}{" ✎" if k == given else ""}</span><div class="meter"><i style="width:{v * 100:.1f}%;'
                   f'background:{LCOL.get(k, GOLD) if k in (given, sugg) else "#4A5670"}"></i></div><b>{v:.0%}</b></div>' for k, v in p.items())


def show_findings(texts: list[str], classes: list[str], y: np.ndarray, P: np.ndarray, res: dict, flipped: np.ndarray | None = None, key: str = "f") -> None:
    iss, sug, mar = res["issues"], res["suggested"], res["margin"]
    n = len(y)
    k1, k2, k3 = st.columns(3)
    k1.metric("Rows analysed", f"{n:,}")
    k2.metric("Flagged as suspicious", f"{int(iss.sum()):,}", f"{iss.mean():.1%} of rows", delta_color="off")
    k3.metric("Estimated label noise", f"{iss.mean():.1%}", help="Share of rows the detector believes carry the wrong label")
    cn = res["C_cal"] / np.maximum(res["C_cal"].sum(1, keepdims=True), 1e-9)
    fig = go.Figure(go.Heatmap(z=cn, x=classes, y=classes, text=[[f"{v:.0%}<br>({c:.0f})" for v, c in zip(r, rc)] for r, rc in zip(cn, res["C_cal"])],
                               texttemplate="%{text}", colorscale=[[0, "#10131f"], [1, GOLD]], showscale=False, xgap=4, ygap=4,
                               hovertemplate="given %{y} → likely %{x}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="given label")
    fig.update_xaxes(title="likely true class")
    fig.update_layout(title="Confident joint (row-normalised): where labels and reality disagree")
    show_fig(style_fig(fig, 340, legend=False), f"cj_{key}")
    order = np.argsort(-mar)
    order = [i for i in order if iss[i]][:200]
    tbl = pd.DataFrame({"text": [texts[i][:160] for i in order], "given": [classes[y[i]] for i in order],
                        "detective says": [classes[sug[i]] for i in order], "suspicion": [round(float(mar[i]), 3) for i in order]})
    if flipped is not None:
        tbl.insert(0, "really flipped?", ["✅ yes" if flipped[i] else "❌ no (natural / ambiguous)" for i in order])
    st.dataframe(tbl, hide_index=True, width="stretch", height=380, column_config={"suspicion": st.column_config.ProgressColumn("suspicion", min_value=-1.0, max_value=1.0, format="%.2f")})
    full = pd.DataFrame({"text": texts, "given": [classes[v] for v in y], "detective_says": [classes[v] for v in sug], "suspicion": mar, "flagged": iss})
    st.download_button("⬇️ Download all rows with suspicion scores (CSV)", full.sort_values("suspicion", ascending=False).to_csv(index=False).encode(),
                       "label_detective_results.csv", "text/csv", key=f"dl_{key}")


# ══════════════════════════════════════════════════════════════════════════════
# 1 · CASE FILES
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("### Browse the suspicious labels")
    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.3, 1])
    given = f1.multiselect("Given label", LABELS, default=LABELS)
    sugg = f2.multiselect("Detective suggests", LABELS, default=LABELS)
    agr = f3.selectbox("Annotator agreement", ["All", "Annotators disagreed (< 1.0)", "Unanimous (= 1.0)"])
    only = f4.toggle("Flagged only", True)
    min_sus = st.slider("Minimum suspicion (higher = the detective is more sure the label is wrong)", -1.0, 1.0, 0.0, 0.05)
    D = TS[TS.label_name.isin(given) & TS.suggested_label.isin(sugg) & (TS.margin >= min_sus)]
    if only:
        D = D[D.issue]
    if agr.startswith("Annotators"):
        D = D[D.agree < 1.0]
    elif agr.startswith("Unanimous"):
        D = D[D.agree >= 1.0]
    D = D.sort_values("margin", ascending=False).reset_index(drop=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Matching tweets", f"{len(D):,}")
    m2.metric("Where humans also disagreed", f"{(D.agree < 1).mean() * 100:.0f}%" if len(D) else "—")
    m3.metric("Average suspicion", f"{D.margin.mean():.2f}" if len(D) else "—")
    if D.empty:
        st.info("No tweets match these filters.")
    else:
        view = D.head(300)
        st.dataframe(view.assign(text=view.text_raw.str.slice(0, 150))[["text", "label_name", "suggested_label", "agree", "margin"]].rename(
            columns={"label_name": "given", "suggested_label": "detective says", "agree": "annotator agreement", "margin": "suspicion"}),
            hide_index=True, width="stretch", height=300,
            column_config={"suspicion": st.column_config.ProgressColumn("suspicion", min_value=-1.0, max_value=1.0, format="%.2f")})
        st.download_button("⬇️ Download these tweets (CSV)", D.to_csv(index=False).encode(), "case_files.csv", "text/csv")
        st.markdown("#### Open a case")
        opts = list(range(min(len(D), 200)))
        pick = st.selectbox("Case file", opts, format_func=lambda i: f"#{i + 1} · {D.text_raw[i][:70]}…")
        r = D.iloc[pick]
        probs = {"negative": r.p_neg, "neutral": r.p_neu, "positive": r.p_pos}
        st.markdown(h(f"""<div class="case"><div class="tw">{html.escape(str(r.text_raw))}</div>
            <span class="chip" style="color:{LCOL[r.label_name]};border-color:{LCOL[r.label_name]}">given label: {r.label_name}</span>
            <span class="chip y">detective suggests: {r.suggested_label}</span>
            <span class="chip {'r' if r.agree < 1 else 'g'}">annotator agreement {r.agree:.2f}</span>
            <span class="chip">suspicion {r.margin:+.2f}</span>
            <div style="margin-top:14px">{prob_html(probs, r.label_name, r.suggested_label)}</div>
            <div class="muted" style="margin-top:10px">These probabilities come from models that never saw this tweet. ✎ marks the given label.</div></div>"""), unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# 2 · TRY IT YOURSELF
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    t1, t2 = st.tabs(["🧪 Break the labels", "📂 Your own CSV"])

    @st.cache_data(show_spinner=False)
    def break_labels(n: int, rate: float, fast: bool, seed: int):
        base = TS[TS.agree >= 1.0].sample(min(n, int((TS.agree >= 1.0).sum())), random_state=seed).reset_index(drop=True)
        texts = [core.clean_text(t) for t in base.text_raw]
        y = base.label_name.map({c: i for i, c in enumerate(LABELS)}).to_numpy()
        yn, flip = core.inject_noise(y, rate, seed)
        P = core.oof_probs(texts, yn, fast=fast)
        res = core.find_label_issues(P, yn)
        return base.text_raw.tolist(), yn, flip, P, res

    with t1:
        st.markdown("### Corrupt a clean dataset, then watch the detective find the damage")
        st.caption("We take tweets that all annotators agreed on, secretly flip some labels, and ask the detective to find them. Because we know which labels we flipped, we can score it.")
        c1, c2, c3 = st.columns(3)
        n_rows = c1.slider("Tweets", 500, 3000, 1200, 100)
        rate = c2.slider("Share of labels to flip", 0.05, 0.40, 0.20, 0.05, format="%.2f")
        fast = c3.toggle("Fast mode (word model only)", True)
        if st.button("🔎 Corrupt the labels and investigate", type="primary", key="break_btn"):
            with st.spinner("Scoring every tweet with 5-fold cross-validation…"):
                st.session_state["break"] = break_labels(n_rows, rate, fast, 7)
        if "break" in st.session_state:
            texts, yn, flip, P, res = st.session_state["break"]
            p, r_, f_ = core.det_scores(res["issues"], flip)
            a, b, c = st.columns(3)
            a.metric("Labels secretly flipped", f"{int(flip.sum()):,}")
            b.metric("Caught by the detective", f"{r_:.0%}", f"{int((res['issues'] & flip).sum())} of {int(flip.sum())}", delta_color="off")
            c.metric("Flagged that were really flipped", f"{p:.0%}", help="A lower bound: the rest may be natural label errors or genuinely ambiguous tweets")
            show_findings(texts, LABELS, yn, P, res, flipped=flip, key="break")
            st.caption("Precision is a lower bound: the ❌ rows are not always innocent — many are real annotation mistakes or genuinely ambiguous tweets that were already in the data.")
        else:
            st.info("Pick the settings and press the button. Fast mode takes a few seconds.")

    with t2:
        st.markdown("### Run the detective on your own data")
        st.caption("Upload a CSV with a text column and a label column (2–10 classes). Up to 5,000 rows are analysed. Nothing is stored.")
        up = st.file_uploader("CSV file", type=["csv"], key="up")
        if up is not None:
            try:
                dfu = pd.read_csv(up)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read this CSV: {exc}")
                dfu = None
            if dfu is not None and len(dfu) > 20:
                cols = list(dfu.columns)
                guess_t = next((c for c in cols if c.lower() in ("text", "review", "comment", "sentence", "content", "tweet")), cols[0])
                guess_l = next((c for c in cols if c.lower() in ("label", "sentiment", "class", "category", "target", "y")), cols[-1])
                u1, u2, u3 = st.columns(3)
                tcol = u1.selectbox("Text column", cols, index=cols.index(guess_t))
                lcol = u2.selectbox("Label column", cols, index=cols.index(guess_l))
                ufast = u3.toggle("Fast mode (word model only)", True, key="ufast")
                work = dfu[[tcol, lcol]].dropna().astype(str)
                work = work[work[tcol].str.len() > 2].sample(min(5000, len(work)), random_state=0).reset_index(drop=True)
                classes = sorted(work[lcol].unique().tolist())
                vc = work[lcol].value_counts()
                if not 2 <= len(classes) <= 10:
                    st.warning(f"The label column has {len(classes)} distinct values; this tool needs between 2 and 10 classes.")
                elif vc.min() < 5:
                    st.warning(f"Class '{vc.idxmin()}' has only {vc.min()} rows; every class needs at least 5.")
                elif st.button("🔎 Find suspicious labels", type="primary", key="own_btn"):
                    with st.spinner(f"Cross-validating {len(work):,} rows…"):
                        yu = work[lcol].map({c: i for i, c in enumerate(classes)}).to_numpy()
                        texts_c = [core.clean_text(t) for t in work[tcol]]
                        Pu = core.oof_probs(texts_c, yu, fast=ufast)
                        st.session_state["own"] = (work[tcol].tolist(), classes, yu, Pu, core.find_label_issues(Pu, yu))
        if "own" in st.session_state:
            tx, cl, yu, Pu, ru = st.session_state["own"]
            show_findings(tx, cl, yu, Pu, ru, key="own")
        elif up is None:
            st.info("No file yet. You can test the app with the sample file from the Kaggle notebook's `train_scored.csv` (columns `text_raw` and `label_name`).")

# ══════════════════════════════════════════════════════════════════════════════
# 3 · EVIDENCE
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("### 1 · Does the detective agree with the human annotators?")
    st.caption("Each tweet in this dataset stores how strongly the crowd workers agreed. We never showed that column to the detective.")
    ag = pd.cut(TS.agree, [0, .6, .999, 1.0], labels=["< 0.6", "0.6 – < 1", "= 1.0 (unanimous)"])
    ab = TS.groupby(ag, observed=True).agg(tweets=("issue", "size"), flagged=("issue", lambda s: s.mean() * 100)).reset_index()
    e1, e2 = st.columns([1.2, 1], gap="large")
    with e1:
        fig = go.Figure(go.Bar(x=ab["agree"].astype(str), y=ab["flagged"], marker_color=[RED, GOLD, TEAL][:len(ab)],
                               text=[f"{v:.1f}%<br>n={n:,}" for v, n in zip(ab.flagged, ab.tweets)], textposition="outside", cliponaxis=False))
        fig.update_yaxes(title="% flagged", range=[0, max(ab.flagged) * 1.3 + 1])
        fig.update_xaxes(title="annotator agreement")
        fig.update_layout(title="The less the humans agreed, the more the detective flags")
        show_fig(style_fig(fig, 340, legend=False), "ag")
    with e2:
        md(f"""<div class="card"><h4>What this means</h4><ul>
            <li>AUROC of the suspicion score for “annotators disagreed”: <b>{RES['agreement_auroc']:.3f}</b> (0.5 = useless).</li>
            <li>Flag rate: <b>{RES['flag_rate_low_agree']:.1f}%</b> on low-agreement tweets vs <b>{RES['flag_rate_unanimous']:.1f}%</b> on unanimous ones.</li>
            <li>Unanimous does not mean correct: some flagged unanimous tweets are real mistakes the whole crowd made, others are genuinely ambiguous.</li></ul></div>""")

    st.markdown("### 2 · Controlled experiment: labels we deliberately broke")
    nz = NOISE.copy()
    x = [f"{int(round(v * 100))}% noise" for v in nz.noise]
    g1, g2 = st.columns(2, gap="large")
    with g1:
        fig = go.Figure()
        for col, c in [("noisy (no cleaning)", RED), ("random removal (control)", GREY), ("cleaned (flagged removed)", TEAL), ("oracle (true labels)", VIO)]:
            fig.add_trace(go.Bar(x=x, y=nz[col] * 100, name=col, marker_color=c))
        fig.update_yaxes(title="accuracy on trusted test (%)", range=[60, 95])
        fig.update_layout(barmode="group", title="Cleaning recovers accuracy when labels are noisy")
        show_fig(style_fig(fig, 380), "noise_acc")
    with g2:
        fig = go.Figure()
        for col, c in [("precision", TEAL), ("recall", RED), ("precision@n", GOLD)]:
            fig.add_trace(go.Scatter(x=nz.noise * 100, y=nz[col], mode="lines+markers", name=col, line=dict(color=c, width=3), marker=dict(size=9)))
        fig.update_yaxes(range=[0, 1.02], title="score")
        fig.update_xaxes(title="injected noise (%)")
        fig.update_layout(title="Detector quality on known flips")
        show_fig(style_fig(fig, 380), "noise_det")
    st.caption("Precision is a lower bound: the 'clean' base is only as clean as human annotators are, so some flagged rows are natural errors that were never injected.")

    st.markdown("### 3 · The honest result: cleaning the real labels")
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        cd = CLEAN.copy()
        fig = go.Figure(go.Bar(x=cd["variant"], y=cd["acc_trusted"] * 100,
                               marker_color=[RED if v == "baseline" else GREY if "random" in v else TEAL if ("remove" in v or "relabel" in v) else GOLD for v in cd["variant"]],
                               text=[f"{v * 100:.2f}" for v in cd["acc_trusted"]], textposition="outside", cliponaxis=False))
        fig.update_yaxes(title="trusted-test accuracy (%)", range=[max(0, cd.acc_trusted.min() * 100 - 3), cd.acc_trusted.max() * 100 + 1.5])
        fig.update_layout(title="Removing / relabelling flagged tweets (real data)")
        show_fig(style_fig(fig, 380, legend=False), "clean_eff")
    with c2:
        bs = RES["bootstrap_vs_baseline_trusted"]
        names = list(bs.keys())
        fig = go.Figure()
        for i, nm in enumerate(names):
            d_ = bs[nm]
            fig.add_trace(go.Scatter(x=[d_["diff"] * 100], y=[nm], mode="markers", marker=dict(size=12, color=GOLD),
                                     error_x=dict(type="data", symmetric=False, array=[(d_["hi"] - d_["diff"]) * 100], arrayminus=[(d_["diff"] - d_["lo"]) * 100], color=GOLD),
                                     showlegend=False, hovertemplate="%{y}: %{x:+.2f} pts<extra></extra>"))
        fig.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,.5)")
        fig.update_xaxes(title="change vs baseline (accuracy points, 95% CI)")
        fig.update_layout(title="Paired bootstrap on the trusted test set")
        show_fig(style_fig(fig, 380, legend=False), "boot")
    md("""<div class="card"><h4>Why didn't cleaning help on the real data?</h4><ul>
        <li><b>Little noise to remove.</b> 72% of tweets are unanimous and the model is already strong; at 20–30% injected noise cleaning clearly helps, at ~10% only slightly.</li>
        <li><b>Removing data costs something.</b> Even dropping the same number of <i>random</i> tweets lowers accuracy a bit.</li>
        <li><b>Many flags are hard, not wrong.</b> “neutral” vs “negative” is ambiguous (e.g. a complaint with no emotional words), so the detective also flags legitimate edge cases.</li>
        <li><b>The test set shares the annotators' conventions.</b> The trusted test rewards agreeing with the original labelling style, even where that style is debatable.</li></ul>
        <p>Takeaway: use the detective to <b>review</b> suspicious labels (many are real errors, see the Case Files), not to delete them blindly.</p></div>""")

# ══════════════════════════════════════════════════════════════════════════════
# 4 · HOW IT WORKS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    md("""<div class="flow">
        <div class="step"><b>1 · Score</b><span>Two text models give each tweet class probabilities using 5-fold out-of-fold prediction</span></div>
        <div class="step"><b>2 · Thresholds</b><span>Per class: the model's average confidence on tweets that carry that label</span></div>
        <div class="step"><b>3 · Confident joint</b><span>Count tweets labelled i that the model confidently places in class j</span></div>
        <div class="step"><b>4 · Calibrate</b><span>Scale the joint to the true class counts to estimate the noise rate</span></div>
        <div class="step"><b>5 · Prune</b><span>Flag the largest-margin tweets in each off-diagonal cell</span></div></div>""")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("### The idea")
        st.markdown("A model trained on noisy labels still tends to be right about most examples. When it is **confidently** at odds with the given label, the label is probably wrong.")
        st.latex(r"t_j=\frac{1}{|X_j|}\sum_{x\in X_j}\hat p(y=j\mid x)")
        st.latex(r"C[i][j]=\big|\{x\in X_i:\hat p(y=j\mid x)\ge t_j\}\big|")
        st.latex(r"\text{suspicion}(x)=\max_{k\ne \tilde y}\hat p(k\mid x)-\hat p(\tilde y\mid x)")
    with b:
        st.markdown("### Honest limitations")
        md("""<div class="card"><ul>
            <li>The detector only knows what the models learned; very subtle or sarcastic labels can slip through.</li>
            <li>Flags are <b>candidates for review</b>, not verdicts; several are ambiguous rather than wrong.</li>
            <li>Evaluated on one dataset (airline tweets, 3 classes) with simple TF-IDF models.</li>
            <li>Injected noise is synthetic; real annotator mistakes are more systematic.</li>
            <li>Confident learning is from Northcutt, Jiang &amp; Chuang (2021); this is a from-scratch implementation of the core idea.</li></ul></div>""")
    st.caption("References: Northcutt et al. 2021, “Confident Learning: Estimating Uncertainty in Dataset Labels” · Twitter US Airline Sentiment (Figure Eight / CrowdFlower).")
