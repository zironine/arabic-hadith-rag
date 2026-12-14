"""
Islamic Hadith RAG: web application.      Run from the project root:   streamlit run app/app.py

Pages: Home (search), Collection (browse the indexed hadiths), Settings, Privacy Center, Help.

Every passage shown comes from the dataset through the real retrieval pipeline. An AI-generated answer, when
one exists, is labelled and sits apart from the original text. Nothing is written to disk: the latest result is
kept in this browser session's memory only (so you can sort and expand it) and Reset clears it.
"""
import html
import re
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` and `config` importable

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import config  # noqa: E402
from src import llm, rag  # noqa: E402  (importing `src` applies the privacy hardening)
from src.embedder import embedder_loaded, get_embedder  # noqa: E402
from src.errors import EmbeddingModelError, HadithRAGError  # noqa: E402
from src.index import assert_compatible, index_info, open_collection  # noqa: E402
from src.prompts import NOT_FOUND_AR  # noqa: E402
from src.rag import Status  # noqa: E402
from src.retriever import Hadith  # noqa: E402
from src.text_utils import clean_raw  # noqa: E402

st.set_page_config(page_title="Islamic Hadith RAG", page_icon="📖", layout="wide", initial_sidebar_state="expanded")
S = st.session_state

# =========================================================================================================== artwork
# Inline SVG only: nothing is fetched from the internet, so the browser contacts no third party.
SVG_LOGO = """<svg viewBox="0 0 240 150" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Mosque and crescent">
<g fill="none" stroke="#d9bd86" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
<path d="M110 2a22 22 0 1 0 14 38a17 17 0 1 1-14-38z"fill="#e6cd9d" stroke="none"/>
<path d="M120 138v-34c0-26 26-26 26-46"/><path d="M120 138V104c0-26-26-26-26-46"/>
<path d="M92 138v-40c0-20 28-20 28-40c0 20 28 20 28 40v40" fill="#d9bd86" fill-opacity=".14"/>
<path d="M38 138V86m0 0l-6-10l6-14l6 14l-6 10z M202 138V86m0 0l-6-10l6-14l6 14l-6 10z"/>
<path d="M34 100h8M198 100h8"/><path d="M60 138v-30c0-12 14-12 14-24c0 12 14 12 14 24v30"/>
<path d="M152 138v-30c0-12 14-12 14-24c0 12 14 12 14 24v30"/><path d="M14 138h212"/>
<circle cx="120" cy="40" r="2.4" fill="#e6cd9d"/><path d="M60 30l2 5l5 2l-5 2l-2 5l-2-5l-5-2l5-2z" fill="#e6cd9d" stroke="none"/>
<path d="M186 40l1.6 4l4 1.6l-4 1.6l-1.6 4l-1.6-4l-4-1.6l4-1.6z" fill="#e6cd9d" stroke="none"/></g></svg>"""

_LAMP = """<g transform="translate({x},0)"><line x1="0" y1="0" x2="0" y2="{h}" stroke="#8a6b3a" stroke-width="2"/>
<circle cx="0" cy="{c}" r="70" fill="url(#hg-halo)"/>
<path d="M-10 {h}H10L19 {h2}H-19Z" fill="#7b5a2a"/>
<path d="M-21 {h2}H21L27 {h3}Q0 {h4} -27 {h3}Z" fill="url(#hg-lamp)" stroke="#9c7a43" stroke-width="3"/>
<g stroke="#8a6b3a" stroke-width="1.6"><line x1="-9" y1="{h2}" x2="-11" y2="{h3}"/><line x1="0" y1="{h2}" x2="0" y2="{h4}"/><line x1="9" y1="{h2}" x2="11" y2="{h3}"/></g>
<path d="M-27 {h3}H27L17 {h5}H-17Z" fill="#7b5a2a"/><circle cx="0" cy="{h6}" r="4" fill="#9c7a43"/></g>"""


def _lamp(x: int, h: int) -> str:
    return _LAMP.format(x=x, h=h, c=h + 52, h2=h + 14, h3=h + 70, h4=h + 92, h5=h + 86, h6=h + 92)


def _minaret(x: int, top: int) -> str:
    return (f'<g transform="translate({x},0)"><rect x="-15" y="{top + 60}" width="30" height="{330 - top - 60}" fill="#f7efe2"/>'
            f'<rect x="-15" y="{top + 60}" width="11" height="{330 - top - 60}" fill="#e6d8be" opacity=".7"/>'
            f'<rect x="-22" y="{top + 100}" width="44" height="9" rx="3" fill="#efe3cc"/><rect x="-19" y="{top + 160}" width="38" height="8" rx="3" fill="#efe3cc"/>'
            f'<path d="M-15 {top + 60}L0 {top}L15 {top + 60}Z" fill="#5f8f78"/><path d="M-15 {top + 60}L0 {top}L0 {top + 60}Z" fill="#4c7a64"/>'
            f'<circle cx="0" cy="{top - 6}" r="4" fill="#d9bd86"/>'
            f'<path d="M-5 {top + 190}v26a5 5 0 0 0 10 0v-26a5 5 0 0 0-10 0z" fill="#d8c7a6"/></g>')


SVG_HERO = (
    '<svg viewBox="0 0 1440 330" preserveAspectRatio="xMidYMax slice" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><radialGradient id="hg-glow" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#fff3d9" stop-opacity=".95"/>'
    '<stop offset="1" stop-color="#fff3d9" stop-opacity="0"/></radialGradient>'
    '<radialGradient id="hg-halo" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#ffd27a" stop-opacity=".75"/>'
    '<stop offset="1" stop-color="#ffd27a" stop-opacity="0"/></radialGradient>'
    '<linearGradient id="hg-lamp" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffe6a6"/><stop offset="1" stop-color="#e9a93e"/></linearGradient>'
    '<linearGradient id="hg-dome" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7aa88f"/><stop offset="1" stop-color="#4c7a64"/></linearGradient></defs>'
    '<ellipse cx="1010" cy="215" rx="560" ry="230" fill="url(#hg-glow)"/>'
    '<path d="M0 292C220 246 400 292 590 262S930 248 1130 276S1350 266 1440 246V330H0Z" fill="#ead6d6" opacity=".75"/>'
    '<g transform="translate(905,0)">' + _minaret(60, 40) + _minaret(430, 70) +
    '<rect x="120" y="205" width="250" height="125" fill="#f7efe2"/><rect x="120" y="205" width="70" height="125" fill="#e6d8be" opacity=".6"/>'
    '<path d="M140 205C140 120 350 120 350 205Z" fill="url(#hg-dome)"/><path d="M140 205C140 150 195 128 245 126V205Z" fill="#fff" opacity=".12"/>'
    '<rect x="243" y="92" width="4" height="30" fill="#d9bd86"/><circle cx="245" cy="88" r="5" fill="#d9bd86"/>'
    '<g fill="#d8c7a6"><path d="M140 330v-52a16 16 0 0 1 32 0v52z"/><path d="M229 330v-52a16 16 0 0 1 32 0v52z"/><path d="M318 330v-52a16 16 0 0 1 32 0v52z"/></g>'
    '<rect x="470" y="232" width="110" height="98" fill="#f1e6d1"/><path d="M478 232C478 178 572 178 572 232Z" fill="url(#hg-dome)"/>'
    '<circle cx="525" cy="170" r="4" fill="#d9bd86"/></g>'
    + _lamp(150, 46) + _lamp(268, 12) +
    '<g fill="none" stroke="#5a5a52" stroke-width="2" stroke-linecap="round"><path d="M1190 62q8-9 16 0q8-9 16 0"/>'
    '<path d="M1250 40q6-7 12 0q6-7 12 0"/><path d="M1130 96q6-7 12 0q6-7 12 0"/><path d="M1300 92q5-6 10 0q5-6 10 0"/></g>'
    '<g fill="#86a982" opacity=".55"><ellipse cx="40" cy="14" rx="56" ry="15" transform="rotate(28 40 14)"/>'
    '<ellipse cx="22" cy="58" rx="44" ry="13" transform="rotate(-12 22 58)"/><ellipse cx="150" cy="10" rx="40" ry="12" transform="rotate(20 150 10)"/>'
    '<ellipse cx="1400" cy="300" rx="50" ry="14" transform="rotate(-30 1400 300)"/><ellipse cx="1360" cy="316" rx="40" ry="12" transform="rotate(10 1360 316)"/></g>'
    '</svg>')

_SKYLINE = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 300 170' preserveAspectRatio='xMidYMax slice'>"
            "<g fill='rgba(217,189,134,.16)'><path d='M0 170V128l6-14l6 14v12h10v-18c0-14 22-14 22-30c0 16 22 16 22 30v18h10V110l5-12l5 12v30h14V120"
            "c0-24 40-24 40-52c0 28 40 28 40 52v20h14v-30l5-12l5 12v30h10v-18c0-14 22-14 22-30c0 16 22 16 22 30v18h10v-12l6-14l6 14V170Z'/>"
            "<path d='M0 170v-18c30-10 60-8 90 0s60 8 90-2s80 6 120 4V170Z' opacity='.7'/></g></svg>")
SKYLINE_URI = "data:image/svg+xml;utf8," + urllib.parse.quote(_SKYLINE)

SVG_SHIELD = ("<svg width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='#f3e3bd' stroke-width='2' stroke-linecap='round' "
              "stroke-linejoin='round'><path d='M12 3l8 3v6c0 5-3.5 8-8 9c-4.5-1-8-4-8-9V6z'/><path d='M8.5 12l2.5 2.5l4.5-5'/></svg>")
SVG_LOCK = ("<svg width='34' height='34' viewBox='0 0 24 24' fill='none' stroke='#e6cd9d' stroke-width='1.8' stroke-linecap='round' "
            "stroke-linejoin='round'><rect x='5' y='11' width='14' height='9' rx='2'/><path d='M8 11V8a4 4 0 0 1 8 0v3'/><circle cx='12' cy='15.5' r='1.2' fill='#e6cd9d'/></svg>")
SVG_BOOK = ("<svg width='30' height='30' viewBox='0 0 24 24' fill='none' stroke='#1d4a38' stroke-width='1.8' stroke-linecap='round' "
            "stroke-linejoin='round'><path d='M12 6c-2-1.5-5-2-8-2v14c3 0 6 .5 8 2c2-1.5 5-2 8-2V4c-3 0-6 .5-8 2z'/><path d='M12 6v14'/></svg>")
SVG_SEARCH = ("<svg width='26' height='26' viewBox='0 0 24 24' fill='none' stroke='#1d4a38' stroke-width='2' stroke-linecap='round'>"
              "<circle cx='11' cy='11' r='7'/><path d='M20 20l-3.5-3.5'/></svg>")
SVG_CHEV = ("<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.4' stroke-linecap='round' "
            "stroke-linejoin='round'><path d='M9 6l6 6l-6 6'/></svg>")
SVG_BARS = ("<svg width='22' height='22' viewBox='0 0 24 24' fill='#1d4a38'><rect x='3' y='11' width='4' height='9' rx='1'/>"
            "<rect x='10' y='5' width='4' height='15' rx='1'/><rect x='17' y='9' width='4' height='11' rx='1'/></svg>")
ORNAMENT = ("<svg width='170' height='16' viewBox='0 0 170 16' fill='none' stroke='#c9a46a' stroke-width='1.4'><path d='M0 8h66M104 8h66'/>"
            "<path d='M85 1l7 7l-7 7l-7-7z' fill='#e6cd9d'/><circle cx='70' cy='8' r='1.6' fill='#c9a46a'/><circle cx='100' cy='8' r='1.6' fill='#c9a46a'/></svg>")

# ============================================================================================================== style
CSS = """
<style>
:root{
  --g9:#0b2d22; --g8:#0f3a2c; --g7:#16503b; --g6:#1f6b4d; --g5:#2f8a64;
  --gold:#c9a46a; --gold-l:#e6cd9d; --gold-d:#9a7840;
  --cream:#fbf6ec; --cream2:#f4ead8; --paper:#f6ecdb; --ink:#2b2a22; --muted:#6b6858; --rule:#e2d5ba;
  --warn:#7a4d00; --warn-bg:#fff0cf; --bad:#8a2a2a; --bad-bg:#fbe9e6; --info-bg:#e9f1e6;
  --serif:Georgia,"Palatino Linotype","Book Antiqua",Palatino,"Times New Roman",serif;
  --arabic:"Amiri","Noto Naskh Arabic","Traditional Arabic","Sakkal Majalla","Segoe UI",serif;
}
html, body, [data-testid="stAppViewContainer"], .stApp{font-family:var(--serif); color:var(--ink);}
[data-testid="stAppViewContainer"]{background:linear-gradient(180deg,#f7eddc 0%,#f4e8d3 100%);}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stAppDeployButton"]{display:none;}
.block-container{padding:0 2rem 0 2rem !important; max-width:none !important;}
h1,h2,h3,h4{font-family:var(--serif) !important;}
input[type="text"]{unicode-bidi:plaintext;}

/* ------------------------------------------------------------ sidebar */
[data-testid="stSidebar"] {
    background:
        url("__SKY__") bottom / 100% auto no-repeat,
        linear-gradient(180deg, var(--g8) 0%, var(--g9) 100%);
    border-right: 1px solid #0a261c;
}

[data-testid="stSidebar"] > div {
    background: transparent;
}

[data-testid="stSidebarHeader"] {
    padding: .4rem .6rem;
    height: auto;
}

[data-testid="stSidebarHeader"] button,
[data-testid="stSidebarCollapsedControl"] button {
    color: var(--gold-l);
}

[data-testid="stSidebarUserContent"] {
    padding: 0 1.1rem 1rem !important;
}
section[data-testid="stSidebar"] > div{background:transparent;}
[data-testid="stSidebarHeader"]{padding:.4rem .6rem; height:auto;}
[data-testid="stSidebarHeader"] button, [data-testid="stSidebarCollapsedControl"] button{color:var(--gold-l);}
[data-testid="stSidebarUserContent"]{padding:0 1.1rem 1rem !important;}
.sb-brand{text-align:center; margin:-.6rem 0 .2rem;}
.sb-brand svg{width:190px; height:auto;}
.sb-title{font-size:1.55rem; line-height:1.2; color:#f3e7cd; margin:.1rem 0 .25rem; white-space:nowrap;}
.sb-tag{font-style:italic; color:#d8cba9; font-size:.84rem; white-space:nowrap;}
.sb-orn{text-align:center; margin:.9rem 0 1.1rem;}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.45rem;}
section[data-testid="stSidebar"] .stButton, section[data-testid="stSidebar"] [data-testid="stButton"]{width:100% !important;}
section[data-testid="stSidebar"] .stButton button span[data-testid="stIconMaterial"]{font-size:1.45rem; color:inherit;}
section[data-testid="stSidebar"] .stButton button{width:100% !important; justify-content:flex-start; gap:.85rem; border-radius:999px; padding:.7rem 1.1rem;
  background:transparent; border:1px solid transparent; color:#efe3c6; font-family:var(--serif); font-size:1.12rem; box-shadow:none;}
section[data-testid="stSidebar"] .stButton button p{font-size:1.12rem; font-family:var(--serif);}
section[data-testid="stSidebar"] .stButton button:hover{background:rgba(230,205,157,.12); border-color:rgba(230,205,157,.35); color:#fff;}
section[data-testid="stSidebar"] .stButton button[kind="primary"]{background:linear-gradient(180deg,#f3e3bd,#d9bd86); color:#16372a;
  box-shadow:0 2px 10px rgba(0,0,0,.28); border-color:#f3e3bd;}
section[data-testid="stSidebar"] .stButton button[kind="primary"]:hover{color:#0e2a20; border-color:#fff;}
.sb-private svg{flex:none;}
.sb-private{margin-top:1.6rem; border:1px solid rgba(230,205,157,.55); border-radius:20px; padding:.9rem 1rem; display:flex; gap:.8rem;
  align-items:center; background:rgba(8,30,22,.55); color:#efe3c6; font-size:.9rem; line-height:1.35;}

/* ------------------------------------------------------------ hero */
.hero{position:relative; margin:0 -2rem 1.4rem; height:350px; overflow:hidden; text-align:center;
  background:linear-gradient(180deg,#f5d8c4 0%,#f1dcd7 45%,#e7e2ea 100%);}
.hero > svg{position:absolute; inset:0; width:100%; height:100%;}
.hero-in{position:relative; z-index:2; padding-top:1.7rem;}
.hero .bism{font-family:var(--arabic); font-size:2.1rem; color:#33291a; line-height:1.5; direction:rtl;}
.hero h1{font-size:clamp(2rem,4.2vw,3.4rem) !important; font-weight:600; color:#231f16; margin:.1rem 0 0 !important; padding:0 !important; letter-spacing:-.005em;}
.hero .sub{font-style:italic; font-size:1.4rem; color:#2f2b20; margin:.35rem 0 .7rem;}
.hero .pill{position:absolute; top:1.1rem; right:1.6rem; z-index:3; display:flex; gap:.55rem; align-items:center; background:var(--g8);
  color:#f3e7cd; padding:.55rem 1.05rem; border-radius:999px; font-size:.98rem; box-shadow:0 3px 12px rgba(0,0,0,.25);}
.dot{width:10px; height:10px; border-radius:50%; display:inline-block;}
.dot.ok{background:#3ddc84; box-shadow:0 0 8px #3ddc84;} .dot.ext{background:#f2b53c; box-shadow:0 0 8px #f2b53c;}
.pagehead{margin:1.6rem 0 1.2rem;} .pagehead h1{font-size:2.3rem !important; margin:0 !important; padding:0 !important; color:#231f16;}
.pagehead p{color:var(--muted); font-style:italic; margin:.2rem 0 0;}

/* ------------------------------------------------------------ cards */
.st-key-querycard, .st-key-resultscard, .st-key-statscard, .st-key-plain1, .st-key-plain2{
  background:var(--cream); border:1px solid #eadfc7; border-radius:22px; padding:1.1rem 1.3rem 1.2rem;
  box-shadow:0 6px 22px rgba(120,92,40,.13);}
.st-key-querycard{margin-top:-3.4rem; position:relative; z-index:5;}
.qlabel{display:flex; align-items:center; gap:.6rem; font-size:1.3rem; font-weight:600; color:#26231a; margin:.1rem 0 .55rem;}
.qlabel.small{font-size:1.08rem; font-weight:500; margin:.35rem 0 .6rem;}
.qlabel .i{display:inline-flex; width:17px; height:17px; border:1.4px solid #8a8573; border-radius:50%; align-items:center; justify-content:center;
  font-size:.72rem; color:#6b6858; cursor:help; font-style:italic;}
.vline{border-left:1px solid var(--rule); height:100%;}

[data-testid="stTextInput"] div[data-baseweb="input"], div[data-baseweb="select"] > div{background:#fffaf0 !important; border:1px solid #dcc79b !important;
  border-radius:14px !important; min-height:48px;}
[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within{border-color:var(--g6) !important;
  box-shadow:0 0 0 3px rgba(31,107,77,.16);}
[data-testid="stTextInput"] div[data-baseweb="base-input"], div[data-baseweb="select"] > div > div{background:transparent !important;}
[data-testid="stTextInput"] input{font-family:var(--serif); font-size:1.05rem; color:var(--ink);}
[data-testid="stSlider"] [role="slider"]{background:var(--g6) !important; box-shadow:0 0 0 4px rgba(31,107,77,.18);}
[data-testid="stSlider"] [data-testid="stThumbValue"]{color:var(--g7); font-weight:600;}
[data-testid="stMain"] .stButton button, [data-testid="stFormSubmitButton"] button{border-radius:16px; font-family:var(--serif); font-size:1.08rem;
  padding:.62rem 1.25rem; border:1px solid #d8c394; background:#fbf3e1; color:#2b2a22; min-height:48px;}
[data-testid="stMain"] .stButton button p, [data-testid="stFormSubmitButton"] button p{font-size:1.08rem; font-family:var(--serif);}
[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"], [data-testid="stMain"] .stButton button[kind="primary"]{
  background:linear-gradient(180deg,var(--g7),var(--g9)); color:#f6ecd2; border-color:var(--g9); box-shadow:0 4px 12px rgba(11,45,34,.35);}
[data-testid="stFormSubmitButton"] button:hover, [data-testid="stMain"] .stButton button:hover{border-color:var(--g6); color:var(--g7);}
[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover{color:#fff; border-color:var(--gold);}
.cap{color:var(--muted); font-size:.86rem; margin-top:.3rem;}
[data-testid="stToggle"] label p{font-family:var(--serif); font-size:1rem;}
[data-testid="stToggle"] [data-baseweb="checkbox"] > div:first-child{background:#d9ceb4;}
[data-testid="stForm"]{border:none !important; padding:0 !important;}

/* ------------------------------------------------------------ results */
.rh{display:flex; align-items:center; gap:.8rem; flex-wrap:wrap; padding:.1rem 0 .4rem;}
.rh h3{font-size:1.55rem; margin:0; font-weight:600; color:#231f16;}
.rh .count{background:#e0eedb; color:#1d5a3a; border:1px solid #b9d6b2; border-radius:999px; padding:.18rem .85rem; font-size:.98rem;}
.hrow{border:1px solid #eadfc7; border-radius:16px; background:#fffaf0; margin:.7rem 0; box-shadow:0 2px 8px rgba(120,92,40,.08);}
.hrow summary{list-style:none; cursor:pointer; display:grid; grid-template-columns:104px 1px 1fr auto; gap:1.15rem; align-items:center; padding:.8rem 1rem;}
.hrow summary::-webkit-details-marker{display:none;}
.hrow summary:focus-visible{outline:3px solid var(--g5); outline-offset:2px; border-radius:16px;}
.sim{background:#f6eddb; border:1px solid #eadfc7; border-radius:12px; text-align:center; padding:.5rem .4rem .55rem;}
.sim span{display:block; font-size:.95rem; color:#4d4a3b;} .sim b{display:block; font-size:1.7rem; line-height:1.15; color:#26231a; font-weight:600;}
.sim i{display:block; height:6px; border-radius:6px; margin:.35rem .45rem 0; background:#dcd3bd; position:relative; overflow:hidden;}
.sim i::after{content:""; position:absolute; inset:0; width:var(--w); background:linear-gradient(90deg,var(--g6),var(--g5));}
.vsep{background:linear-gradient(180deg,transparent,#d9ceb4,transparent); width:1px; height:64px;}
.q{font-size:1.28rem; line-height:1.4; color:#26231a;}
.src{font-size:1rem; color:#4d4a3b; margin-top:.35rem;}
.tag{display:inline-block; margin-left:.5rem; background:#e0eedb; color:#1d5a3a; border-radius:999px; padding:0 .6rem; font-size:.82rem; border:1px solid #b9d6b2;}
.vbtn{display:inline-flex; align-items:center; gap:.5rem; border:1px solid #e0d3b4; border-radius:999px; padding:.55rem 1.05rem; background:#fbf3e1;
  color:#2b2a22; font-size:1rem; box-shadow:0 2px 6px rgba(120,92,40,.12);}
.hrow[open] .vbtn svg{transform:rotate(90deg);} .hrow summary:hover .vbtn{border-color:var(--g6); color:var(--g7);}
.more{border-top:1px solid var(--rule); padding:.9rem 1.2rem 1.1rem;}
.more .ar{direction:rtl; text-align:right; font-family:var(--arabic); font-size:1.5rem; line-height:2.15; color:#1f1d16;}
.more .en{margin-top:.5rem; line-height:1.65; max-width:80ch; color:#2b2a22;}
.more .meta{color:var(--muted); font-size:.88rem; margin-top:.7rem;} .more a{color:var(--g6);}
.hrow.dim{opacity:.78;}
.empty{text-align:center; color:var(--muted); padding:1.6rem .5rem; line-height:1.6;}

.ai{border:1.6px dashed var(--g6); background:#eef5ea; border-radius:16px; padding:1rem 1.2rem 1.1rem; margin-bottom:1.1rem;}
.ai .lab{font-weight:600; color:var(--g7); font-size:1.02rem;} .ai .note{color:var(--muted); font-size:.88rem; margin:.1rem 0 .55rem;}
.ai .body{font-size:1.1rem; line-height:1.7; unicode-bidi:plaintext;}
.notice{border-radius:14px; padding:.8rem 1.05rem; margin-bottom:1rem; line-height:1.55; font-size:1rem;}
.notice.warn{background:var(--warn-bg); color:var(--warn);} .notice.bad{background:var(--bad-bg); color:var(--bad);} .notice.info{background:var(--info-bg); color:#27432f;}
.notice ul{margin:.3rem 0 .2rem 1.1rem; padding:0;} .notice .ar{direction:rtl; text-align:right; display:block; margin-top:.25rem; font-family:var(--arabic); font-size:1.15rem;}

/* ------------------------------------------------------------ statistics */
.st-title{display:flex; align-items:center; gap:.6rem; font-size:1.3rem; font-weight:600; color:#26231a; margin-bottom:.9rem;}
.ring{--p:0; width:158px; height:158px; border-radius:50%; margin:.2rem auto 1.1rem; display:grid; place-items:center;
  background:conic-gradient(var(--g6) calc(var(--p)*1%), #e6e0cc 0);}
.ring > div{width:122px; height:122px; border-radius:50%; background:var(--cream); display:grid; place-items:center; text-align:center; padding-top:.2rem;}
.ring b{display:block; font-size:2.3rem; line-height:1; color:#1c1a14; font-weight:600;} .ring span{display:block; font-size:.82rem; color:#4d4a3b; margin-top:.15rem;}
.stat{display:flex; gap:.8rem; align-items:center; margin:.75rem 0;} .stat .ic{width:26px; text-align:center; color:var(--g6); font-size:1.25rem;}
.stat small{display:block; color:#4d4a3b; font-size:.95rem;} .stat strong{display:block; font-size:1.3rem; color:#1c1a14; font-weight:600;}

/* ------------------------------------------------------------ footer + misc */
.footer{margin:2.2rem -2rem 0; background:linear-gradient(180deg,var(--g8),var(--g9)); color:#efe3c6; text-align:center; padding:1.1rem 1rem;
  font-style:italic; font-size:1.12rem; letter-spacing:.01em; border-top:3px solid var(--gold);}
.footer span{color:var(--gold); margin:0 1.1rem;}
.tile{background:#fffaf0; border:1px solid #eadfc7; border-radius:16px; padding:.9rem 1.1rem;} .tile small{color:var(--muted);} .tile b{display:block; font-size:1.7rem;}
.kv{display:grid; grid-template-columns:230px 1fr; gap:.4rem 1rem; line-height:1.55; margin-bottom:.9rem;} .kv div:nth-child(odd){color:var(--muted);}
code{background:#efe5cf; padding:.05rem .35rem; border-radius:6px; font-size:.92em;}
@media (max-width: 900px){
  .hrow summary{grid-template-columns:84px 1fr; row-gap:.6rem;} .vsep{display:none;} .vbtn{grid-column:1 / -1; justify-self:start;}
  .st-key-querycard{margin-top:-2rem;} .hero .pill{position:static; margin:.5rem auto 0; width:max-content;}
}
@media (prefers-reduced-motion: reduce){ *{transition:none !important; animation:none !important;} }
</style>
""".replace("__SKY__", SKYLINE_URI)
st.markdown(CSS, unsafe_allow_html=True)


# =========================================================================================================== helpers
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


@st.cache_data(ttl=300, show_spinner=False)
def _index_summary() -> dict:
    col = open_collection()
    info = index_info(col)
    assert_compatible(info)
    return {"count": info.count, "dim": info.dim}


@st.cache_data(ttl=20, show_spinner=False)
def _provider_status(name: str, model: str) -> tuple[bool, str]:
    return llm.provider_status(name, model)


@st.cache_data(show_spinner=False)
def _catalog() -> pd.DataFrame:
    df = pd.read_csv(config.CSV_PATH, encoding="utf-8-sig")
    df["chapter"] = df["Chapter_Title_English_Clean"].fillna("")
    return df


def _label(name: str, model: str | None = None) -> str:
    return f"{'Ollama' if name == 'ollama' else 'Gemini'} ({model or llm.default_model(name)})"


def _ensure_embedder() -> str:
    """Load BAAI/bge-m3 once, before the first search. Returns an error message, or '' when ready."""
    if embedder_loaded():
        return ""
    if S.get("embed_error") and not S.pop("retry_embed", False):
        return S["embed_error"]
    try:
        with st.spinner("Loading the embedding model BAAI/bge-m3 (the first start can take a minute)..."):
            get_embedder()
        S.pop("embed_error", None)
        return ""
    except EmbeddingModelError as err:
        S["embed_error"] = err.user_message
        return err.user_message


def notice(kind: str, inner: str) -> None:
    html_block(f"<div class='notice {kind}'>{inner}</div>")


def _number_part(ref_id: str) -> str:
    return ref_id.partition(":")[2]


def _sort_key(h: Hadith):
    num = _number_part(h.ref_id)
    m = re.match(r"(\d+)(.*)", num)
    return (h.collection, int(m.group(1)) if m else 0, m.group(2) if m else num)


def _quote(h: Hadith, limit: int = 170) -> str:
    text = h.english or h.arabic
    if len(text) > limit:
        text = text[: limit - 1].rsplit(" ", 1)[0] + "…"
    return text


def hadith_row(h: Hadith, cited: bool, is_open: bool, dim: bool = False) -> str:
    sim = max(0.0, 1.0 - h.distance)
    link = f" &nbsp;<a href='{esc(h.url)}' target='_blank' rel='noopener noreferrer'>Open on sunnah.com</a>" if h.url else ""
    meta = " | ".join(x for x in [esc(h.in_book), f"Grade: {esc(h.grade)}", esc(h.chapter_en), f"similarity {sim:.3f}"] if x)
    tag = "<span class='tag'>Cited in the answer</span>" if cited else ""
    english = f"<div class='en'>{esc(h.english)}</div>" if h.english else ""
    return (f"<details class='hrow{' dim' if dim else ''}'{' open' if is_open else ''}><summary>"
            f"<div class='sim'><span>Similarity</span><b>{sim:.2f}</b><i style='--w:{sim * 100:.0f}%'></i></div><div class='vsep'></div>"
            f"<div><div class='q'>“{esc(_quote(h))}”</div><div class='src'>Source: {esc(h.collection)} ({esc(_number_part(h.ref_id))}){tag}</div></div>"
            f"<span class='vbtn'>View Details {SVG_CHEV}</span></summary>"
            f"<div class='more'><div class='ar'>{esc(h.arabic)}</div>{english}<div class='meta'>{meta}{link}</div></div></details>")


def page_head(title: str, subtitle: str) -> None:
    html_block(f"<div class='pagehead'><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>")


def privacy_mode() -> tuple[str, str]:
    """('ok'|'ext', sidebar sentence) describing what the CURRENT configuration does with a question."""
    if "gemini" in llm.provider_chain():
        return "ext", ("Private by default. If Gemini is used, your question and the passages are sent to it, "
                       "and the app tells you.")
    return "ok", "Your data is private and stays on your device"


# ==================================================================================================== session state
GEN_AUTO = "Automatic" + (f" ({_label(config.LLM_PRIMARY).split(' ')[0]}" + (
    f", then {_label(config.LLM_FALLBACK).split(' ')[0]})" if config.LLM_FALLBACK not in ("none", config.LLM_PRIMARY) else ")"))
GEN_OPTIONS = {GEN_AUTO: None, _label("ollama"): "ollama", _label("gemini"): "gemini"}
SORTS = ["Sort by: Relevance", "Sort by: Reference"]
PAGES = [("Home", ":material/home:"), ("Collection", ":material/menu_book:"), ("Settings", ":material/settings:"),
         ("Privacy Center", ":material/shield:"), ("Help", ":material/help:")]
S.setdefault("page", "Home")
S.setdefault("result", None)
S.setdefault("meta", {})
S.setdefault("error", "")
S.setdefault("cfg_k", config.TOP_K)
S.setdefault("cfg_sim", round(1.0 - config.MAX_DISTANCE, 2))
S.setdefault("cfg_gen", GEN_AUTO)


def _nav_button(label: str, **kwargs) -> None:
    """A button that fills its container, on both older and newer Streamlit versions."""
    try:
        st.button(label, width="stretch", **kwargs)
    except TypeError:
        st.button(label, use_container_width=True, **kwargs)


def _goto(page: str) -> None:
    S["page"] = page


def _reset() -> None:
    S["query"] = ""
    S["result"], S["meta"], S["error"] = None, {}, ""


def _set_query(text: str) -> None:
    S["query"] = text


embed_error = _ensure_embedder()
try:
    IDX = _index_summary()
    idx_ok = True
except HadithRAGError as err:
    IDX, idx_ok, idx_problem = {"count": 0, "dim": 0}, False, err.user_message

# ========================================================================================================== sidebar
with st.sidebar:
    html_block(f"<div class='sb-brand'>{SVG_LOGO}<div class='sb-title'>Islamic Hadith RAG</div>"
               f"<div class='sb-tag'>Search • Retrieve • Explore with Privacy</div></div><div class='sb-orn'>{ORNAMENT}</div>")
    for name, icon in PAGES:
        _nav_button(name, key=f"nav_{name}", icon=icon, type="primary" if S["page"] == name else "secondary",
                    on_click=_goto, args=(name,))
    mode, sentence = privacy_mode()
    html_block(f"<div class='sb-private'>{SVG_LOCK}<div>{esc(sentence)}</div></div>")

# ============================================================================================================== pages


def page_home() -> None:
    mode, _ = privacy_mode()
    tip = ("Everything runs on this computer." if mode == "ok" else
           "An external provider (Gemini) is configured as an answer generator or fallback. See the Privacy Center.")
    html_block(f"<div class='hero'>{SVG_HERO}<div class='pill' title='{esc(tip)}'>{SVG_SHIELD}<span>Privacy First</span><span class='dot {mode}'></span></div>"
               "<div class='hero-in'><div class='bism'>بسم الله الرحمن الرحيم</div><h1>Find the most relevant Hadiths</h1>"
               "<div class='sub'>with semantic search and your preferred AI model</div></div></div>")

    if embed_error:
        notice("bad", esc(embed_error))
        if st.button("Retry loading the model", key="retry"):
            S["retry_embed"] = True
            st.rerun()
    if not idx_ok:
        notice("bad", esc(idx_problem))

    chain = llm.provider_chain()
    with st.container(key="querycard"):
        with st.form("ask", border=False):
            c1, c2, c3 = st.columns([2.25, 1.35, 1.15], gap="large")
            with c1:
                html_block(f"<div class='qlabel'>{SVG_SEARCH}<span>Your Query</span></div>")
                question = st.text_input("Your query", key="query", label_visibility="collapsed", max_chars=config.MAX_QUESTION_CHARS,
                                         placeholder="e.g. about patience, knowledge, or any topic…")
                b1, b2, _sp = st.columns([1.25, 0.8, 1.4])
                go = b1.form_submit_button("Search Hadiths", type="primary", icon=":material/search:")
                b2.form_submit_button("Reset", icon=":material/refresh:", on_click=_reset)
            with c2:
                html_block("<div class='qlabel small'>Similarity Threshold <span class='i' title='Only passages at least this similar to "
                           "your question (cosine similarity from 0 to 1) are used. Higher is stricter.'>i</span></div>")
                sim = st.slider("Similarity threshold", 0.10, 0.95, float(S["cfg_sim"]), 0.01, key="sim_w", label_visibility="collapsed")
            with c3:
                html_block("<div class='qlabel small'>Select LLM <span class='i' title='Which service writes the short AI answer. "
                           "Retrieval never depends on it.'>i</span></div>")
                gen = st.selectbox("Select LLM", list(GEN_OPTIONS), index=list(GEN_OPTIONS).index(S["cfg_gen"]), key="gen_w",
                                   label_visibility="collapsed")
                pick = [GEN_OPTIONS[gen]] if GEN_OPTIONS[gen] else chain
                states = [f"{'Ollama' if p == 'ollama' else 'Gemini'} {'ready' if _provider_status(p, llm.default_model(p))[0] else 'unavailable'}"
                          for p in pick]
                html_block(f"<div class='cap'>{esc(', '.join(states))}</div>")

    if go:
        S["cfg_sim"], S["cfg_gen"] = sim, gen
        if embed_error or not idx_ok:
            S["result"], S["error"] = None, "Search is unavailable until the problem shown above is fixed. Run python -m src.doctor for details."
        else:
            t0 = time.perf_counter()
            try:
                with st.spinner("Searching the collection…"):
                    res = rag.answer(question, k=int(S["cfg_k"]), provider=GEN_OPTIONS[gen], max_distance=1.0 - sim)
                S["result"], S["error"] = res, ""
                S["meta"] = {"elapsed": time.perf_counter() - t0, "total": IDX["count"]}
            except HadithRAGError as err:
                S["result"], S["error"] = None, err.user_message
            except Exception as err:  # never print the question in an error message
                S["result"], S["error"] = None, f"Unexpected error ({type(err).__name__}). Run python -m src.doctor to check the setup."

    res = S["result"]
    html_block("<div style='height:1rem'></div>")
    if S["error"]:
        notice("bad", esc(S["error"]))
    if res is None:
        _empty_state()
        return
    _results(res)


def _empty_state() -> None:
    left, right = st.columns([3.1, 1.15], gap="large")
    with left, st.container(key="resultscard"):
        html_block(f"<div class='rh'>{SVG_BOOK}<h3>Retrieved Hadiths</h3></div>"
                   "<div class='empty'>Type a question above and press <b>Search Hadiths</b>.<br>"
                   "Results appear here, exactly as they are written in the dataset.</div>")
        html_block("<div class='cap' style='margin-top:.6rem'>Try one of these:</div>")
        examples = ["ما فضل الصدق؟", "What did the Prophet say about charity?", "ما فضل صيام ست من شوال؟"]
        cols = st.columns([1, 1.9, 1.4, 1.2][: len(examples) + 1])
        for i, (c, ex) in enumerate(zip(cols, examples)):
            c.button(ex, key=f"ex{i}", on_click=_set_query, args=(ex,))
    with right, st.container(key="statscard"):
        _stats(None, {})


def _stats(res, meta: dict) -> None:
    if res is None:
        pct, retrieved, took, answered = 0, "–", "–", "–"
    else:
        pct = round(100 * len(res.relevant) / len(res.candidates)) if res.candidates else 0
        retrieved, took = str(len(res.candidates)), f"{meta.get('elapsed', 0):.1f}s"
        answered = _label(res.provider, res.model) if res.provider else "–"
    html_block(f"<div class='st-title'>{SVG_BARS}<span>Search Statistics</span></div>"
               f"<div class='ring' style='--p:{pct}'><div><div><b>{pct}%</b><span>Relevant Results</span></div></div></div>"
               f"<div class='stat'><div class='ic'>▤</div><div><small>Total Hadiths</small><strong>{IDX['count']:,}</strong></div></div>"
               f"<div class='stat'><div class='ic'>✓</div><div><small>Retrieved</small><strong>{retrieved}</strong></div></div>"
               f"<div class='stat'><div class='ic'>◷</div><div><small>Search Time</small><strong>{took}</strong></div></div>"
               f"<div class='stat'><div class='ic'>✦</div><div><small>Answer by</small><strong style='font-size:1.02rem'>{esc(answered)}</strong></div></div>")


def _results(res) -> None:
    S["meta"].setdefault("elapsed", 0.0)
    cited = {h.key for h in res.cited}
    left, right = st.columns([3.1, 1.15], gap="large")

    with left:
        # ---- AI answer or the reason there is none (always apart from the original text)
        if res.status is Status.ANSWERED:
            who = _label(res.provider, res.model)
            html_block(f"<div class='ai'><div class='lab'>AI-generated answer</div>"
                       f"<div class='note'>Written by {esc(who)} using only the passages below. Check it against the original text.</div>"
                       f"<div class='body'>{esc(res.answer).replace(chr(10), '<br>')}</div></div>")
            if res.fallback_used:
                first = res.attempts[0]
                notice("warn", f"The primary provider ({esc(_label(first.provider, first.model))}) failed: {esc(first.message)}<br>"
                               f"This answer was generated by {esc(who)}, so your question and the retrieved passages were sent to that service.")
        elif res.status is Status.NO_RELEVANT_HADITH:
            notice("info", "No hadith in the indexed collection is close enough to this question to answer it. "
                           "Try rephrasing, or lower the similarity threshold." f"<span class='ar'>{esc(NOT_FOUND_AR)}</span>")
        elif res.status is Status.INSUFFICIENT_EVIDENCE:
            notice("info", "The closest passages do not answer this question, so no answer is given. You can still read them below."
                           f"<span class='ar'>{esc(NOT_FOUND_AR)}</span>")
        elif res.status is Status.UNVERIFIED_ANSWER:
            notice("warn", "The language model's answer did not cite any of the retrieved passages, so it was withheld rather than "
                           "shown unverified. The passages it was given are below.")
        elif res.status is Status.LLM_UNAVAILABLE:
            items = "".join(f"<li><b>{esc(_label(a.provider, a.model))}</b>: {esc(a.message)}</li>" for a in res.attempts)
            notice("bad", f"No answer could be generated.<ul>{items}</ul>The passages retrieved for your question are shown below, without an AI answer.")
        else:
            notice("warn", esc(res.message))
        if res.fatwa_note:
            notice("info", "This tool only quotes texts and gives no religious rulings. For a ruling, please consult a qualified scholar."
                           "<span class='ar'>هذه الأداة تعرض النصوص فقط ولا تُصدر فتاوى. للحكم الشرعي يُرجى سؤال أهل العلم.</span>")

        # ---- retrieved hadiths
        with st.container(key="resultscard"):
            n = len(res.relevant)
            h1, h2, h3 = st.columns([2.1, 1.15, 1.05], gap="small", vertical_alignment="center")
            h1.markdown(f"<div class='rh'>{SVG_BOOK}<h3>Retrieved Hadiths</h3><span class='count'>{n} result{'s' if n != 1 else ''} found</span></div>",
                        unsafe_allow_html=True)
            sort = h2.selectbox("Sort", SORTS, key="sort", label_visibility="collapsed")
            show = h3.toggle("Show Details", key="show_details")
            rows = sorted(res.relevant, key=_sort_key) if sort == SORTS[1] else sorted(res.relevant, key=lambda h: h.distance)
            if rows:
                html_block("".join(hadith_row(h, h.key in cited, show) for h in rows))
            else:
                html_block("<div class='empty'>Nothing within the similarity threshold.</div>")
            below = [h for h in res.candidates if h.key not in {x.key for x in res.relevant}]
            if below:
                with st.expander(f"Closest passages below the threshold ({len(below)})"):
                    st.caption("These were retrieved but are less similar than your threshold, so they were not sent to the language model.")
                    html_block("".join(hadith_row(h, False, False, dim=True) for h in sorted(below, key=lambda h: h.distance)))
            if res.candidates:
                with st.expander("Retrieval details"):
                    st.dataframe(pd.DataFrame([{
                        "reference": h.ref_id, "collection": h.collection, "similarity": round(max(0.0, 1 - h.distance), 4),
                        "within threshold": h.distance <= res.threshold, "cited in answer": h.key in cited} for h in res.candidates]),
                        hide_index=True)
                    st.caption(f"Similarity threshold {1 - res.threshold:.2f}. Similarity is 1 minus the cosine distance; higher means closer in meaning.")

    with right, st.container(key="statscard"):
        _stats(res, S["meta"])


def page_collection() -> None:
    page_head("Collection", "The hadiths that are indexed and searchable, exactly as they are in the dataset.")
    df = _catalog()
    counts = df["collection"].value_counts()
    tiles = list(counts.items()) + [("Chapters covered", df["chapter"].nunique())]
    for col, (name, cnt) in zip(st.columns(len(tiles)), tiles):
        col.markdown(f"<div class='tile'><small>{esc(name)}</small><b>{int(cnt):,}</b></div>", unsafe_allow_html=True)
    html_block("<div style='height:.9rem'></div>")
    with st.container(key="plain1"):
        flt = st.text_input("Filter by reference or chapter", key="coll_filter", placeholder="e.g. bukhari:6297, fasting, charity")
        view = df
        if flt.strip():
            f = flt.strip().lower()
            view = df[df["reference_id"].str.lower().str.contains(f, regex=False) | df["chapter"].str.lower().str.contains(f, regex=False)
                      | df["English_Text"].fillna("").str.lower().str.contains(f, regex=False)]
        st.caption(f"{len(view):,} of {len(df):,} hadiths")
        st.dataframe(view[["collection", "reference_id", "In-book reference", "chapter"]].rename(
            columns={"reference_id": "reference", "In-book reference": "in book"}), hide_index=True, height=320)
        if len(view):
            ref = st.selectbox("Open a hadith", view["reference_id"].tolist(), key="coll_open")
            row = view[view["reference_id"] == ref].iloc[0]
            h = Hadith(row["reference_id"], row["collection"], str(row["Reference"]) if str(row["Reference"]).startswith(config.SUNNAH_URL_PREFIX) else "",
                       str(row["In-book reference"]), row["chapter"], "", clean_raw(row["Arabic_Text"]), clean_raw(str(row["English_Text"]) if pd.notna(row["English_Text"]) else ""), 1.0)
            html_block(f"<details class='hrow' open><summary style='display:block'><div class='src'><b>{esc(h.collection)} ({esc(_number_part(h.ref_id))})</b></div></summary>"
                       f"<div class='more'><div class='ar'>{esc(h.arabic)}</div><div class='en'>{esc(h.english)}</div>"
                       f"<div class='meta'>{esc(h.in_book)} | Grade: {esc(h.grade)} | {esc(h.chapter_en)}"
                       + (f" &nbsp;<a href='{esc(h.url)}' target='_blank' rel='noopener noreferrer'>Open on sunnah.com</a>" if h.url else "") + "</div></div></details>")


def page_settings() -> None:
    page_head("Settings", "Retrieval options and the state of every component.")
    with st.container(key="plain1"):
        st.markdown("**Retrieval**")
        S["cfg_k"] = st.slider("Passages to retrieve per search", 1, 12, int(S["cfg_k"]), key="k_w")
        st.caption("The similarity threshold and the answer generator are on the Home page.")
    with st.container(key="plain2"):
        st.markdown("**System status**")
        rows = [("Embedding model", f"{config.EMBED_MODEL}: " + (f"ready ({get_embedder().device})" if embedder_loaded() else "not loaded")),
                ("Vector index", f"{IDX['count']:,} hadiths, {IDX['dim']} dimensions, cosine distance" if idx_ok else f"unavailable: {idx_problem}")]
        for i, name in enumerate(llm.provider_chain()):
            ok, detail = _provider_status(name, llm.default_model(name))
            rows.append(("Answer generation" if i == 0 else "Fallback", f"{_label(name)}: " + ("ready" if ok else f"unavailable, {detail}")))
        if len(llm.provider_chain()) == 1:
            rows.append(("Fallback", "none configured"))
        html_block("<div class='kv'>" + "".join(f"<div>{esc(k)}</div><div>{esc(v)}</div>" for k, v in rows) + "</div>")
        if embed_error:
            notice("bad", esc(embed_error))
            if st.button("Retry loading the model", key="retry2"):
                S["retry_embed"] = True
                st.rerun()
        st.caption("Providers are configured in the .env file. For a complete check run: python -m src.doctor --embed")


def page_privacy() -> None:
    page_head("Privacy Center", "What happens to your question, and how to check it yourself.")
    mode, _ = privacy_mode()
    chain = llm.provider_chain()
    with st.container(key="plain1"):
        st.markdown("**Where your question is processed**")
        rows = [("Question → embedding", "On this computer (BAAI/bge-m3)"), ("Search in the index", "On this computer (Chroma)")]
        for i, name in enumerate(chain):
            where = "On this computer (Ollama)" if name == "ollama" else "Sent to Google's Gemini servers: the question and the retrieved passages"
            rows.append(("Answer generation" if i == 0 else "Fallback answer generation", where))
        html_block("<div class='kv'>" + "".join(f"<div>{esc(k)}</div><div>{esc(v)}</div>" for k, v in rows) + "</div>")
        if "gemini" in chain:
            notice("warn", "Gemini is configured. It is contacted only if you choose it, or if the primary provider fails; whenever it "
                           "produced an answer, the page says so. Remove GEMINI_API_KEY or set LLM_FALLBACK=none to keep everything local.")
    with st.container(key="plain2"):
        st.markdown("**What is stored**")
        st.markdown("- Nothing is written to disk: questions and answers are not logged, cached or saved.\n"
                    "- The latest result is kept in this browser session's memory so you can sort and expand it. **Reset** clears it, and closing the tab discards it.\n"
                    "- Usage statistics and telemetry are switched off for Streamlit, Chroma and Hugging Face.\n"
                    "- No fonts, scripts or images are loaded from other websites.")
        st.markdown("**Check it yourself**")
        st.code("python -m eval.privacy_test", language="bash")
        st.caption("It asks a question containing a unique marker and searches the project, temp folders and output for it. "
                   "Add --extra <path to your Ollama logs> to include the model server's own logs.")


def page_help() -> None:
    page_head("Help", "How to get good results, and what each message means.")
    with st.container(key="plain1"):
        st.markdown("**Searching**\n\nAsk in Arabic, English or French, for example *ما فضل الصدق؟* or *What did the Prophet say about charity?* "
                    "Questions are matched by meaning, not by exact words. The index holds "
                    f"{IDX['count']:,} hadiths from Sahih al-Bukhari and Sahih Muslim, so a topic that exists in the full books can still be absent here.")
        st.markdown("**Similarity and the threshold**\n\nSimilarity runs from 0 to 1 (1 minus the cosine distance). Only passages at or above the "
                    "threshold are shown and sent to the language model. Raise it for stricter results, lower it to see more.")
        st.markdown("**Original text and AI answers**\n\nEvery hadith in the list is the original text from the dataset. The dashed green box, when "
                    "present, is an AI-generated summary that must cite those hadiths; citations that do not match are removed, and an answer with "
                    "no valid citation is withheld.")
    with st.container(key="plain2"):
        st.markdown("**Messages**")
        html_block("<div class='kv'><div>No hadith is close enough</div><div>Nothing in the index passed the threshold. The language model was not asked.</div>"
                   "<div>The closest passages do not answer</div><div>Related hadiths were found but they do not answer the question.</div>"
                   "<div>Answer withheld</div><div>The model did not cite a retrieved hadith, so its text was not shown.</div>"
                   "<div>No answer could be generated</div><div>Ollama and the fallback are unavailable. The retrieved passages are still shown.</div>"
                   "<div>Rulings</div><div>This tool quotes texts only. It gives no fatwa and no interpretation.</div></div>")


{"Home": page_home, "Collection": page_collection, "Settings": page_settings, "Privacy Center": page_privacy, "Help": page_help}[S["page"]]()

html_block("<div class='footer'><span>✦</span>May Allah make this knowledge beneficial for us all &nbsp;♥<span>✦</span></div>")
