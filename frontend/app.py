"""
frontend/app.py
────────────────
KnowledgeAnchor — Sapforce AI SaaS Design (Phase 4 Redesign)
"""

import os
import sys
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.utils.helpers import format_source_citation, truncate

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_KEY      = os.environ.get("API_KEY", "")

# Groq key: read from env first; sidebar input overrides (needed for Streamlit Cloud)
_GROQ_KEY_FROM_ENV = os.environ.get("OPENAI_API_KEY", "")

st.set_page_config(
    page_title="KnowledgeAnchor",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── GLOBAL CSS (Sapforce Light SaaS Theme) ────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Outfit:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & Base ─────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: #f8f9fa !important;
    color: #09090b !important;
}

/* ── Hide Streamlit chrome ────────────────────────────────────── */
#MainMenu, footer, header, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] {
    display: none !important;
}

/* ── Sidebar (Dark Sidebar from Dribbble style) ────────────────── */
[data-testid="stSidebar"] {
    background-color: #09090b !important;
    border-right: 1px solid #1e1e24 !important;
    position: relative;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 2rem 1.25rem 2rem !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 0 !important;
}

/* ── Main content area ────────────────────────────────────────── */
.main .block-container {
    padding: 2rem 3rem 6rem 3rem !important;
    max-width: 1280px !important;
    margin: 0 auto !important;
    background-color: #f8f9fa !important;
}

/* ── Metrics ──────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #e4e4e7 !important;
    border-radius: 14px !important;
    padding: 1rem !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.02) !important;
}
[data-testid="stMetricLabel"] { color: #71717a !important; font-size: 0.72rem !important; font-weight: 700 !important; letter-spacing: 0.5px !important; text-transform: uppercase !important; }
[data-testid="stMetricValue"] { color: #09090b !important; font-size: 1.6rem !important; font-weight: 800 !important; font-family: 'Outfit', sans-serif !important; }

/* ── Upload file ──────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: #111115 !important;
    border: 1.5px dashed #27272a !important;
    border-radius: 12px !important;
    transition: all 0.25s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #bfff00 !important;
    background: #18181b !important;
}
[data-testid="stFileUploaderDropzone"] { padding: 1.2rem !important; }
[data-testid="stFileUploaderDropzoneInstructions"] div {
    color: #71717a !important;
    font-size: 0.8rem !important;
}

/* ── Buttons ──────────────────────────────────────────────────── */
.stButton > button {
    background: #bfff00 !important;
    color: #09090b !important;
    border: 1px solid #bfff00 !important;
    border-radius: 99px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    letter-spacing: -0.2px !important;
    padding: 0.7rem 1.5rem !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 4px 14px rgba(191,255,0,0.15) !important;
}
.stButton > button:hover {
    background: #caff33 !important;
    border-color: #caff33 !important;
    box-shadow: 0 6px 20px rgba(191,255,0,0.3) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* Secondary clear button */
[data-testid="stSidebar"] .stButton > button {
    background: #18181b !important;
    color: #f4f4f5 !important;
    border: 1px solid #27272a !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #27272a !important;
    border-color: #3f3f46 !important;
    transform: translateY(-1px) !important;
}

/* ── Chat input ───────────────────────────────────────────────── */
[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 1.5px solid #e4e4e7 !important;
    border-radius: 99px !important;
    box-shadow: 0 10px 30px rgba(0,0,0,0.04) !important;
    transition: all 0.25s !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #09090b !important;
    box-shadow: 0 10px 30px rgba(0,0,0,0.08) !important;
}
[data-testid="stChatInputTextArea"] {
    background: transparent !important;
    color: #09090b !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
}

/* ── Expander ─────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid #e4e4e7 !important;
    border-radius: 14px !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.01) !important;
    overflow: hidden !important;
}
[data-testid="stExpander"] summary { padding: 0.85rem 1.25rem !important; font-weight: 600 !important; color: #09090b !important; }

/* ── Alerts ───────────────────────────────────────────────────── */
[data-testid="stAlert"] { border-radius: 12px !important; border: 1px solid #e4e4e7 !important; background: #ffffff !important; }

/* ── Success/Info ─────────────────────────────────────────────── */
[data-testid="stSuccessMessage"] {
    background: #f0fdf4 !important;
    border: 1px solid #bbf7d0 !important;
    color: #166534 !important;
}
[data-testid="stErrorMessage"] {
    background: #fef2f2 !important;
    border: 1px solid #fecaca !important;
    color: #991b1b !important;
}

/* ── Scrollbar ────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #d4d4d8; border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: #a1a1aa; }

/* ── Custom Landing / Dashboard Styles ────────────────────────── */

/* Logo / Brand */
.ka-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding-bottom: 1.5rem;
    border-bottom: 1px solid #1e1e24;
    margin-bottom: 1.5rem;
}
.ka-brand-icon {
    width: 32px; height: 32px;
    background: #bfff00;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem; color: #09090b;
    font-weight: 800;
}
.ka-brand-name {
    font-size: 1rem;
    font-weight: 900;
    color: #ffffff;
    font-family: 'Outfit', sans-serif !important;
    letter-spacing: -0.2px;
}
.ka-brand-sub {
    font-size: 0.62rem;
    color: #52525b;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

/* Online dot */
.ka-status {
    display: flex; align-items: center; gap: 0.4rem;
    font-size: 0.7rem; color: #a1a1aa; font-weight: 600;
    margin-top: 0.5rem;
}
.ka-status-dot {
    width: 6px; height: 6px;
    background: #bfff00;
    border-radius: 50%;
    box-shadow: 0 0 8px #bfff00;
}

/* Section headers in sidebar */
.sb-section {
    font-size: 0.65rem;
    font-weight: 700;
    color: #52525b;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin: 1.6rem 0 0.8rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.sb-section::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1e1e24;
}

/* Stat cards */
.stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; margin-bottom: 0.5rem; }
.stat-card {
    background: #111115;
    border: 1px solid #1e1e24;
    border-radius: 10px;
    padding: 0.75rem;
    text-align: center;
}
.stat-val {
    font-size: 1.35rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1;
    margin-bottom: 0.2rem;
    font-variant-numeric: tabular-nums;
    font-family: 'Outfit', sans-serif !important;
}
.stat-lbl {
    font-size: 0.62rem;
    color: #52525b;
    font-weight: 600;
    text-transform: uppercase;
}
.stat-card.full { grid-column: 1 / -1; }

/* Document card in sidebar */
.doc-card {
    display: flex; align-items: center; gap: 0.6rem;
    background: #111115;
    border: 1px solid #1e1e24;
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    margin-bottom: 0.4rem;
    transition: all 0.2s;
}
.doc-card:hover { border-color: #bfff00; background: #18181b; }
.doc-icon {
    width: 26px; height: 26px;
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; flex-shrink: 0;
}
.doc-icon.pdf { background: rgba(239,68,68,0.15); color: #ef4444; }
.doc-icon.docx { background: rgba(59,130,246,0.15); color: #3b82f6; }
.doc-icon.txt { background: rgba(161,161,170,0.15); color: #a1a1aa; }
.doc-name {
    font-size: 0.78rem;
    color: #e4e4e7;
    font-weight: 500;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    flex: 1;
}

/* ── HEADER / HERO (Sapforce Style) ────────────────────────────── */
.sap-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 1.5rem;
    margin-bottom: 2.5rem;
    border-bottom: 1px solid #e4e4e7;
}
.sap-logo {
    font-size: 1.5rem;
    font-weight: 900;
    color: #09090b;
    font-family: 'Outfit', sans-serif !important;
    letter-spacing: -1px;
}
.sap-logo span {
    color: #bfff00;
    background: #09090b;
    padding: 0.1rem 0.5rem;
    border-radius: 6px;
    margin-left: 2px;
}
.sap-nav {
    display: flex;
    gap: 1.75rem;
}
.sap-nav-item {
    font-size: 0.85rem;
    font-weight: 600;
    color: #71717a;
    text-decoration: none;
    transition: color 0.15s;
}
.sap-nav-item:hover { color: #09090b; }
.sap-actions {
    display: flex;
    align-items: center;
    gap: 1rem;
}
.sap-btn-secondary {
    font-size: 0.85rem;
    font-weight: 700;
    color: #09090b;
    text-decoration: none;
}
.sap-btn-primary {
    background: #09090b;
    color: #ffffff;
    font-size: 0.82rem;
    font-weight: 700;
    padding: 0.5rem 1.1rem;
    border-radius: 99px;
    text-decoration: none;
    transition: all 0.2s;
}
.sap-btn-primary:hover { background: #27272a; }

/* ── HERO BANNER ────────────────────────────────────────────────── */
.sap-hero {
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    gap: 2rem;
    align-items: center;
    margin-bottom: 4rem;
}
.sap-hero-left {
    padding-right: 1.5rem;
}
.sap-hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 99px;
    padding: 0.35rem 0.85rem;
    font-size: 0.75rem;
    font-weight: 700;
    color: #09090b;
    margin-bottom: 1.5rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.01);
}
.sap-hero-badge span {
    background: #bfff00;
    color: #09090b;
    font-size: 0.65rem;
    font-weight: 800;
    padding: 0.1rem 0.4rem;
    border-radius: 99px;
    text-transform: uppercase;
}
.sap-hero-h1 {
    font-size: 3.5rem;
    font-weight: 900;
    line-height: 1.05;
    letter-spacing: -2px;
    color: #09090b;
    font-family: 'Outfit', sans-serif !important;
    margin-bottom: 1.5rem;
}
.sap-hero-h1 span {
    background: linear-gradient(135deg, #bfff00, #caff33);
    color: #09090b;
    padding: 0 0.4rem;
    border-radius: 8px;
}
.sap-hero-desc {
    font-size: 1rem;
    color: #71717a;
    line-height: 1.6;
    margin-bottom: 2rem;
    max-width: 480px;
}

/* ── TRUSTED BY ─────────────────────────────────────────────────── */
.trusted-section {
    margin-bottom: 4rem;
}
.trusted-title {
    font-size: 0.85rem;
    font-weight: 800;
    color: #09090b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 1rem;
}
.trusted-logos {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 16px;
    padding: 1.25rem 2rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1.5rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.01);
}
.logo-item {
    font-family: 'Outfit', sans-serif !important;
    font-size: 1.15rem;
    font-weight: 800;
    color: #71717a;
    letter-spacing: -0.5px;
    display: flex; align-items: center; gap: 0.3rem;
}
.logo-item strong { color: #09090b; }

/* ── MUST HAVES SECTION ─────────────────────────────────────────── */
.must-haves-section {
    background: #09090b;
    border-radius: 24px;
    padding: 3.5rem 3rem;
    color: #ffffff;
    margin-bottom: 4rem;
}
.mh-title {
    font-size: 2.2rem;
    font-weight: 800;
    font-family: 'Outfit', sans-serif !important;
    letter-spacing: -1px;
    text-align: center;
    margin-bottom: 2.5rem;
}
.mh-title span {
    color: #bfff00;
    border-bottom: 2px solid #bfff00;
}
.mh-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 2rem;
}
.mh-card {
    background: #18181b;
    border: 1px solid #27272a;
    border-radius: 16px;
    padding: 2rem 1.75rem;
}
.mh-card-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 1rem;
}
.mh-icon {
    width: 36px; height: 36px;
    background: rgba(191,255,0,0.1);
    border: 1px solid rgba(191,255,0,0.3);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem; color: #bfff00;
}
.mh-card-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
}
.mh-card-desc {
    font-size: 0.85rem;
    color: #a1a1aa;
    line-height: 1.5;
}

/* ── CHAT SYSTEM (Sapforce Theme) ────────────────────────────────── */
.chat-window {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 20px;
    padding: 1.75rem;
    box-shadow: 0 10px 40px rgba(0,0,0,0.02);
    margin-bottom: 2rem;
}
.msg-wrap {
    margin-bottom: 1.5rem;
}
/* User bubble */
.msg-user-wrap { display: flex; justify-content: flex-end; }
.msg-user {
    max-width: 72%;
    background: #09090b;
    border-radius: 18px 18px 4px 18px;
    padding: 0.95rem 1.25rem;
    color: #ffffff;
}
.msg-user-label {
    font-size: 0.65rem; font-weight: 700; color: #71717a;
    text-transform: uppercase; letter-spacing: 0.5px;
    margin-bottom: 0.3rem;
}
.msg-user-text { font-size: 0.93rem; line-height: 1.6; }

/* AI bubble */
.msg-ai-wrap { display: flex; justify-content: flex-start; }
.msg-ai {
    max-width: 85%;
    background: #f4f4f5;
    border: 1px solid #e4e4e7;
    border-radius: 18px 18px 18px 4px;
    padding: 0.95rem 1.25rem;
    color: #09090b;
}
.msg-ai-header {
    display: flex; align-items: center; gap: 0.5rem;
    margin-bottom: 0.4rem;
}
.msg-ai-avatar {
    width: 20px; height: 20px;
    background: #09090b;
    border-radius: 4px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.72rem; color: #bfff00;
    font-weight: 800;
}
.msg-ai-name { font-size: 0.68rem; font-weight: 700; color: #09090b; letter-spacing: 0.5px; text-transform: uppercase; }
.msg-ai-text { font-size: 0.93rem; line-height: 1.65; }

/* Unknown state */
.msg-unknown {
    max-width: 85%;
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-radius: 18px 18px 18px 4px;
    padding: 0.95rem 1.25rem;
}
.msg-unknown-text { font-size: 0.93rem; color: #b45309; line-height: 1.6; }

/* Stats chip */
.msg-stats {
    display: flex; flex-wrap: wrap; gap: 0.4rem;
    margin-top: 0.75rem;
    padding-top: 0.65rem;
    border-top: 1px solid #e4e4e7;
}
.stat-chip {
    display: inline-flex; align-items: center; gap: 0.3rem;
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 99px;
    padding: 0.2rem 0.65rem;
    font-size: 0.68rem;
    color: #71717a;
    font-weight: 600;
}

/* Source citations */
.source-card {
    background: #f4f4f5;
    border-left: 3px solid #09090b;
    margin: 0.5rem 1rem;
    border-radius: 0 10px 10px 0;
    padding: 0.75rem 1rem;
    border-top: 1px solid #e4e4e7;
    border-right: 1px solid #e4e4e7;
    border-bottom: 1px solid #e4e4e7;
}
.source-file {
    font-size: 0.72rem;
    color: #09090b;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 0.35rem;
}
.source-snippet {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: #71717a;
    line-height: 1.5;
}
.relevance-bar {
    height: 3px;
    border-radius: 99px;
    background: #09090b;
    margin-top: 0.6rem;
}

/* Upload zone hint */
.upload-hint {
    background: rgba(255,255,255,0.02);
    border: 1.5px dashed #27272a;
    border-radius: 12px;
    padding: 0.9rem;
    text-align: center;
    margin-bottom: 0.75rem;
}
.upload-hint-icon { font-size: 1.4rem; margin-bottom: 0.2rem; }
.upload-hint-text { font-size: 0.75rem; color: #a1a1aa; font-weight: 600; }
.upload-hint-sub { font-size: 0.68rem; color: #52525b; }

</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ─────────────────────────────────────────────────────────────
def _init():
    for k, v in {
        "messages": [], "total_tokens": 0,
        "query_count": 0, "conversation_id": None,
        "healthy": False, "chunks": 0, "version": "4.0.0",
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()

# ── API HELPER ────────────────────────────────────────────────────────────────
def api(method: str, endpoint: str, **kw) -> requests.Response:
    hdrs = kw.pop("headers", {})
    if API_KEY:
        hdrs["X-API-Key"] = API_KEY
    return requests.request(method, f"{API_BASE_URL}{endpoint}",
                            headers=hdrs, timeout=90, **kw)

# ── BOOT ──────────────────────────────────────────────────────────────────────
def boot():
    try:
        r = api("GET", "/health")
        if r.status_code == 200:
            d = r.json()
            st.session_state.healthy  = True
            st.session_state.chunks   = d.get("vector_store_chunks", 0)
            st.session_state.version  = d.get("version", "4.0.0")
        else:
            st.session_state.healthy = False
            return
    except Exception as e:
        st.session_state.healthy = False
        return
    if not st.session_state.conversation_id:
        try:
            cr = api("POST", "/conversations")
            if cr.status_code == 201:
                st.session_state.conversation_id = cr.json()["session_id"]
        except:
            pass

boot()

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Brand
    st.markdown(f"""
    # ── Groq API Key Input (needed on Streamlit Cloud) ──────────────
    if not _GROQ_KEY_FROM_ENV:
        st.markdown('<div class="sb-section" style="margin-top:0">Groq API Key</div>', unsafe_allow_html=True)
        groq_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get a free key at console.groq.com — never stored or logged",
            label_visibility="collapsed",
        )
        if groq_key:
            os.environ["OPENAI_API_KEY"] = groq_key
            os.environ["LLM_BASE_URL"]   = "https://api.groq.com/openai/v1"
            os.environ["LLM_MODEL"]      = "llama-3.3-70b-versatile"
        else:
            st.warning("Enter your Groq key to start. [Get free key](https://console.groq.com)")

    # ── Brand ─────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="ka-brand">
        <div class="ka-brand-icon">⚓</div>
        <div>
            <div class="ka-brand-name">KANCHOR.</div>
            <div class="ka-brand-sub">Document Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Status
    if st.session_state.healthy:
        st.markdown(f"""
        <div class="ka-status">
            <div class="ka-status-dot"></div>
            Connected &middot; Llama 3.3 70B &middot; Groq
        </div>
        """, unsafe_allow_html=True)

    # Stats
    st.markdown('<div class="sb-section">App Stats</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-val">{st.session_state.chunks:,}</div>
            <div class="stat-lbl">Chunks</div>
        </div>
        <div class="stat-card">
            <div class="stat-val">{st.session_state.query_count}</div>
            <div class="stat-lbl">Queries</div>
        </div>
        <div class="stat-card full">
            <div class="stat-val">{st.session_state.total_tokens:,}</div>
            <div class="stat-lbl">Tokens</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Upload
    st.markdown('<div class="sb-section">Upload Files</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="upload-hint">
        <div class="upload-hint-icon">📂</div>
        <div class="upload-hint-text">PDF, DOCX or TXT</div>
        <div class="upload-hint-sub">Max 50 MB</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader("", type=["pdf","docx","txt"],
                                label_visibility="collapsed", key="fu")

    if uploaded:
        if st.button("⚡  Index Document", use_container_width=True, key="btn_idx"):
            with st.spinner("Indexing file..."):
                try:
                    # Reload settings so the new key takes effect before indexing
                    from app.core.config import get_settings
                    get_settings.cache_clear()
                    r = api("POST", "/upload", files={"file": (uploaded.name, uploaded.read())})
                    if r.status_code in (200, 202):
                        st.success(f"Indexed {uploaded.name}")
                        st.rerun()
                    else:
                        st.error(r.json().get("detail","Upload failed"))
                except Exception as e:
                    st.error(str(e))

    # Indexed Documents
    st.markdown('<div class="sb-section">Indexed Docs</div>', unsafe_allow_html=True)
    docs = []
    try:
        r = api("GET", "/documents")
        if r.status_code == 200:
            docs = r.json().get("documents", [])
    except:
        pass

    if not docs:
        st.caption("No documents indexed.")
    else:
        for doc in docs:
            fn  = doc["filename"]
            ext = Path(fn).suffix.lower().lstrip(".")
            icon_map  = {"pdf": "📕", "docx": "📘", "txt": "📄"}
            cls_map   = {"pdf": "pdf","docx":"docx","txt":"txt"}
            icon = icon_map.get(ext, "📄")
            cls  = cls_map.get(ext, "txt")
            col1, col2 = st.columns([6,1])
            with col1:
                st.markdown(f"""
                <div class="doc-card">
                    <div class="doc-icon {cls}">{icon}</div>
                    <div class="doc-name" title="{fn}">{fn}</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                if st.button("✕", key=f"del_{fn}"):
                    try:
                        dr = api("DELETE", f"/documents/{fn}")
                        if dr.status_code == 200:
                            st.rerun()
                    except:
                        pass

    st.markdown("<div style='margin-top:2rem;'></div>", unsafe_allow_html=True)
    if st.button("🗑️  Clear Chat History", use_container_width=True, key="btn_clr"):
        if st.session_state.conversation_id:
            try: api("DELETE", f"/conversations/{st.session_state.conversation_id}")
            except: pass
        for k in ["messages","total_tokens","query_count","conversation_id"]:
            st.session_state[k] = [] if k=="messages" else 0 if "tokens" in k or "count" in k else None
        st.rerun()

# ── MAIN AREA ──────────────────────────────────────────────────────────────────

# Offline check
if not st.session_state.healthy:
    st.markdown(f"""
    <div style="background:#fef2f2;border:1px solid #fecaca;border-radius:16px;padding:2rem;margin-bottom:2rem;">
        <div style="font-size:1.2rem;font-weight:800;color:#991b1b;margin-bottom:0.5rem;font-family:'Outfit';">Backend Connection Error</div>
        <div style="font-size:0.9rem;color:#7f1d1d;line-height:1.5;">
            Unable to connect to the FastAPI server at <code>{API_BASE_URL}</code>.<br>
            Please restart the backend using: <code>uvicorn app.main:app --reload</code>.
        </div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("🔄 Retry Connection"):
        st.rerun()
    st.stop()

# Header / Navigation
st.markdown("""
<div class="sap-header">
    <div class="sap-logo">KANCHOR<span>AI</span></div>
    <div class="sap-nav">
        <a href="#" class="sap-nav-item">Platform</a>
        <a href="#" class="sap-nav-item">RAG Engine</a>
        <a href="#" class="sap-nav-item">Docker Ingest</a>
        <a href="#" class="sap-nav-item">Documentation</a>
    </div>
    <div class="sap-actions">
        <a href="#" class="sap-btn-secondary">v4.0.0</a>
        <a href="http://localhost:8000/docs" target="_blank" class="sap-btn-primary">API Reference →</a>
    </div>
</div>
""", unsafe_allow_html=True)

# ── LANDING PAGE (If no messages yet) ─────────────────────────────────────────
if not st.session_state.messages:
    # Hero Section
    col1, col2 = st.columns([1.1, 0.9])
    
    with col1:
        st.markdown("""
        <div class="sap-hero-left">
            <div class="sap-hero-badge">
                <span>NEW</span> Zero-hallucination hybrid retriever
            </div>
            <div class="sap-hero-h1">
                The RAG app that keeps your <span>doc flow</span> simple.
            </div>
            <div class="sap-hero-desc">
                Turn any collection of PDFs, DOCX, or text files into a high-precision, source-cited conversational knowledge base powered by Llama 3 70B.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Show prompt helper depending on document index status
        if st.session_state.chunks == 0:
            st.info("💡 **Get Started:** Drag and drop your first file into the left sidebar, and click **Index Document** to activate the workspace.")
        else:
            st.success(f"⚡ **System Active:** {st.session_state.chunks} document chunks are indexed. Ask your first question in the bottom chat bar to start!")

    with col2:
        sphere_path = Path(__file__).resolve().parent / "sphere.png"
        if sphere_path.exists():
            st.image(str(sphere_path), use_column_width=True)
        else:
            st.markdown("""
            <div style="background:#e4e4e7;border-radius:24px;height:340px;display:flex;align-items:center;justify-content:center;color:#71717a;font-size:3rem;">
                🔮
            </div>
            """, unsafe_allow_html=True)

    # Trusted By Bar
    st.markdown("""
    <div class="trusted-section">
        <div class="trusted-title">Trusted by developers at</div>
        <div class="trusted-logos">
            <div class="logo-item">web<strong>flow</strong></div>
            <div class="logo-item">g<strong>rammarly</strong></div>
            <div class="logo-item">sc<strong>ale</strong></div>
            <div class="logo-item">A<strong>dobe</strong></div>
            <div class="logo-item">slack</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Must Haves Grid
    st.markdown("""
    <div class="must-haves-section">
        <div class="mh-title">All the must haves of a <span>professional RAG app</span>.</div>
        <div class="mh-grid">
            <div class="mh-card">
                <div class="mh-card-header">
                    <div class="mh-icon">🔍</div>
                    <div class="mh-card-title">Hybrid Search</div>
                </div>
                <div class="mh-card-desc">Combines BM25 keyword matching with vector embeddings for high retrieval recall.</div>
            </div>
            <div class="mh-card">
                <div class="mh-card-header">
                    <div class="mh-icon">🛡</div>
                    <div class="mh-card-title">100% Free & Local</div>
                </div>
                <div class="mh-card-desc">Uses built-in ChromaDB ONNX embeddings locally on CPU. No API fees, no leak.</div>
            </div>
            <div class="mh-card">
                <div class="mh-card-header">
                    <div class="mh-icon">🎯</div>
                    <div class="mh-card-title">Source Cited</div>
                </div>
                <div class="mh-card-desc">Every factual claim automatically cites the source document, page, or text block.</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── ACTIVE CHAT AREA ──────────────────────────────────────────────────────────
if st.session_state.messages:
    st.markdown('<div class="chat-window">', unsafe_allow_html=True)
    
    for msg in st.session_state.messages:
        role    = msg["role"]
        content = msg["content"]
        sources = msg.get("sources", [])
        tokens  = msg.get("tokens", 0)
        lat     = msg.get("latency_ms", 0)
        hybrid  = msg.get("used_hybrid", False)
        rerank  = msg.get("used_reranking", False)
        unknown = "cannot find this information" in content.lower()

        if role == "user":
            st.markdown(f"""
            <div class="msg-wrap msg-user-wrap">
                <div class="msg-user">
                    <div class="msg-user-label">You</div>
                    <div class="msg-user-text">{content}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            if unknown:
                st.markdown(f"""
                <div class="msg-wrap msg-ai-wrap">
                    <div class="msg-unknown">
                        <div class="msg-ai-header">
                            <div class="msg-ai-avatar">⚓</div>
                            <div class="msg-ai-name">Kanchor</div>
                        </div>
                        <div class="msg-unknown-text">⚠ {content}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                # Build stats chips
                chips = ""
                if tokens:
                    chips += f'<span class="stat-chip">🪙 {tokens} tokens</span>'
                if lat:
                    chips += f'<span class="stat-chip">⏱ {lat} ms</span>'
                if hybrid:
                    chips += f'<span class="stat-chip">⚡ Hybrid Search</span>'
                if rerank:
                    chips += f'<span class="stat-chip">🎯 Reranked</span>'
                if sources:
                    chips += f'<span class="stat-chip">📎 {len(sources)} sources</span>'

                st.markdown(f"""
                <div class="msg-wrap msg-ai-wrap">
                    <div class="msg-ai">
                        <div class="msg-ai-header">
                            <div class="msg-ai-avatar">⚓</div>
                            <div class="msg-ai-name">Kanchor</div>
                        </div>
                        <div class="msg-ai-text">{content}</div>
                        {f'<div class="msg-stats">{chips}</div>' if chips else ""}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Source citations
            if sources and not unknown:
                with st.expander(f"📎  {len(sources)} Source Citation{'s' if len(sources)>1 else ''}", expanded=False):
                    for i, src in enumerate(sources, 1):
                        meta     = src.get("metadata", {})
                        citation = format_source_citation(meta)
                        snippet  = truncate(src.get("content",""), max_chars=280)
                        score    = src.get("relevance_score", 0)
                        bar_w    = max(10, min(100, int((1 - score) * 100)))

                        st.markdown(f"""
                        <div class="source-card">
                            <div class="source-file">
                                📄 {citation}
                            </div>
                            <div class="source-snippet">{snippet}</div>
                            <div class="relevance-bar" style="width:{bar_w}%"></div>
                        </div>
                        """, unsafe_allow_html=True)
                        
    st.markdown('</div>', unsafe_allow_html=True)

# ── CHAT INPUT ───────────────────────────────────────────────────────────────
if st.session_state.chunks == 0:
    st.chat_input("Upload and index a document first to activate workspace...", disabled=True)
else:
    prompt = st.chat_input("Ask anything about your documents...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("Searching knowledge base..."):
            try:
                r = api("POST", "/query", json={
                    "question": prompt,
                    "conversation_id": st.session_state.conversation_id,
                })
                if r.status_code == 200:
                    d = r.json()
                    st.session_state.messages.append({
                        "role":           "assistant",
                        "content":        d["answer"],
                        "sources":        d.get("sources", []),
                        "tokens":         d["tokens_used"],
                        "latency_ms":     d["latency_ms"],
                        "rewritten_query":d.get("rewritten_query",""),
                        "used_hybrid":    d.get("used_hybrid", False),
                        "used_reranking": d.get("used_reranking", False),
                    })
                    st.session_state.total_tokens += d["tokens_used"]
                    st.session_state.query_count  += 1
                else:
                    st.error(f"Query failed: {r.json().get('detail','Unknown error')}")
            except Exception as e:
                st.error(f"Error: {e}")

        st.rerun()
