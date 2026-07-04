"""
frontend/app.py
────────────────
KnowledgeAnchor — Premium Streamlit Chat Interface (Phase 4)

Fully decoupled client calling the FastAPI backend over HTTP.
Does NOT import heavy ML packages or vector databases directly.
"""

import os
import sys
from pathlib import Path
from typing import List

import requests
import streamlit as st

# ── Path Setup ────────────────────────────────────────────────────────────────
# Allow importing utility functions
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.utils.helpers import format_source_citation, truncate

# ── API Connection Configuration ──────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.environ.get("API_KEY", "")

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KnowledgeAnchor — Document Intelligence",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "KnowledgeAnchor: Enterprise RAG System — Phase 4",
    },
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ─── Google Fonts ─────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ─── Global Reset ─────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0e1117;
    color: #e2e8f0;
}

/* ─── Hide Streamlit chrome ─────────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }

/* ─── Main container ────────────────────────────────────────── */
.main .block-container {
    padding: 1.5rem 2rem 2rem 2rem;
    max-width: 1400px;
}

/* ─── Sidebar ───────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #0e1117 100%);
    border-right: 1px solid rgba(99, 179, 237, 0.15);
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }

/* ─── Header banner ─────────────────────────────────────────── */
.ka-header {
    background: linear-gradient(135deg, #0d1b2a 0%, #1a2744 50%, #0d1b2a 100%);
    border: 1px solid rgba(99, 179, 237, 0.2);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255,255,255,0.05);
}
.ka-logo { font-size: 2.4rem; line-height: 1; }
.ka-title { font-size: 1.8rem; font-weight: 700; color: #e2e8f0; letter-spacing: -0.5px; }
.ka-subtitle { font-size: 0.85rem; color: #63b3ed; font-weight: 400; margin-top: 0.15rem; }
.ka-badge {
    margin-left: auto;
    background: rgba(99, 179, 237, 0.1);
    border: 1px solid rgba(99, 179, 237, 0.3);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-size: 0.75rem;
    color: #63b3ed;
    font-weight: 600;
    letter-spacing: 0.5px;
}

/* ─── Chat messages ─────────────────────────────────────────── */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.msg-user {
    background: linear-gradient(135deg, #1a365d 0%, #2a4a7f 100%);
    border: 1px solid rgba(99, 179, 237, 0.25);
    border-radius: 14px 14px 4px 14px;
    padding: 0.9rem 1.2rem;
    margin-left: 15%;
    position: relative;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
}
.msg-user::before {
    content: "You";
    position: absolute;
    top: -0.9rem;
    right: 0.6rem;
    font-size: 0.65rem;
    color: #63b3ed;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.msg-assistant {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 14px 14px 14px 4px;
    padding: 0.9rem 1.2rem;
    margin-right: 10%;
    position: relative;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
}
.msg-assistant::before {
    content: "⚓ KnowledgeAnchor";
    position: absolute;
    top: -0.9rem;
    left: 0.6rem;
    font-size: 0.65rem;
    color: #9f7aea;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.msg-unknown {
    background: linear-gradient(135deg, #2d1b00 0%, #3d2200 100%);
    border: 1px solid rgba(237, 137, 54, 0.3);
    border-radius: 14px 14px 14px 4px;
    padding: 0.9rem 1.2rem;
    margin-right: 10%;
    color: #fbd38d;
}
.msg-content { font-size: 0.95rem; line-height: 1.6; color: #e2e8f0; }

/* ─── Source citations panel ────────────────────────────────── */
.source-panel {
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(99, 179, 237, 0.12);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-top: 0.75rem;
}
.source-item {
    background: rgba(26, 54, 93, 0.4);
    border-left: 3px solid #63b3ed;
    border-radius: 0 8px 8px 0;
    padding: 0.6rem 0.8rem;
    margin-bottom: 0.5rem;
    font-size: 0.82rem;
}
.source-label {
    color: #63b3ed;
    font-weight: 600;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 0.3rem;
}
.source-snippet {
    color: #a0aec0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    line-height: 1.5;
}

/* ─── Stat pills ────────────────────────────────────────────── */
.stat-row { display: flex; gap: 0.5rem; margin-top: 0.6rem; flex-wrap: wrap; }
.stat-pill {
    background: rgba(99, 179, 237, 0.08);
    border: 1px solid rgba(99, 179, 237, 0.2);
    border-radius: 20px;
    padding: 0.2rem 0.6rem;
    font-size: 0.72rem;
    color: #63b3ed;
    font-weight: 500;
}

/* ─── Upload zone ───────────────────────────────────────────── */
.upload-hint {
    background: rgba(99, 179, 237, 0.05);
    border: 1px dashed rgba(99, 179, 237, 0.25);
    border-radius: 10px;
    padding: 0.8rem;
    text-align: center;
    font-size: 0.8rem;
    color: #718096;
    margin-bottom: 0.75rem;
}

/* ─── Section divider ───────────────────────────────────────── */
.section-title {
    font-size: 0.7rem;
    font-weight: 700;
    color: #4a5568;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 1.2rem 0 0.5rem 0;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid rgba(74, 85, 104, 0.3);
}

/* ─── Document list items ───────────────────────────────────── */
.doc-item {
    background: rgba(26, 54, 93, 0.25);
    border: 1px solid rgba(99, 179, 237, 0.1);
    border-radius: 8px;
    padding: 0.5rem 0.75rem;
    margin-bottom: 0.4rem;
    font-size: 0.82rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.doc-icon { font-size: 1rem; }

/* ─── Buttons ───────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #2b6cb0 0%, #3182ce 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 8px rgba(49, 130, 206, 0.35) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #3182ce 0%, #4299e1 100%) !important;
    box-shadow: 0 4px 16px rgba(49, 130, 206, 0.5) !important;
    transform: translateY(-1px) !important;
}
/* Danger / delete button */
.stButton > button[kind="secondary"] {
    background: linear-gradient(135deg, #742a2a 0%, #9b2c2c 100%) !important;
    box-shadow: 0 2px 8px rgba(155, 44, 44, 0.35) !important;
}

/* ─── Input styling ─────────────────────────────────────────── */
.stChatInput textarea, .stTextInput input {
    background: #1a202c !important;
    border-color: rgba(99, 179, 237, 0.25) !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    border-radius: 10px !important;
}
.stChatInput textarea:focus, .stTextInput input:focus {
    border-color: rgba(99, 179, 237, 0.6) !important;
    box-shadow: 0 0 0 2px rgba(99, 179, 237, 0.15) !important;
}

/* ─── Expander ──────────────────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid rgba(99, 179, 237, 0.12) !important;
    border-radius: 10px !important;
    background: rgba(13, 27, 42, 0.5) !important;
}

/* ─── Success / error / warning ─────────────────────────────── */
.stAlert { border-radius: 10px !important; }

/* ─── Scrollbar ─────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0e1117; }
::-webkit-scrollbar-thumb { background: #2d3748; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #4a5568; }
</style>
""", unsafe_allow_html=True)

# ── Session State Initialisation ──────────────────────────────────────────────

def _init_state() -> None:
    defaults = {
        "messages": [],           # List[dict] — chat history
        "total_tokens": 0,        # int — cumulative token usage
        "query_count": 0,         # int — number of queries this session
        "conversation_id": None,  # str — UUID from backend session manager
        "system_healthy": False,  # bool — True once backend connection confirmed
        "vector_chunks": 0,       # int — chunks currently in vector db
        "backend_version": "N/A", # str — API version
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

_init_state()

# ── Helper for API Requests ──────────────────────────────────────────────────

def api_request(method: str, endpoint: str, **kwargs) -> requests.Response:
    """Helper to perform requests to FastAPI with key injection and timeout."""
    headers = kwargs.pop("headers", {})
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    url = f"{API_BASE_URL}{endpoint}"
    return requests.request(method, url, headers=headers, timeout=60, **kwargs)

# ── Backend Connection & Conversation Initialisation ──────────────────────────

def check_backend_and_init_session() -> None:
    """Check API health and initialize conversation session."""
    try:
        health_resp = api_request("GET", "/health")
        if health_resp.status_code == 200:
            data = health_resp.json()
            st.session_state.system_healthy = True
            st.session_state.vector_chunks = data.get("vector_store_chunks", 0)
            st.session_state.backend_version = data.get("version", "4.0.0")
        else:
            st.session_state.system_healthy = False
            st.session_state.init_error = f"API returned non-200 status code: {health_resp.status_code}"
            return
    except Exception as exc:
        st.session_state.system_healthy = False
        st.session_state.init_error = f"Could not connect to backend API at {API_BASE_URL}: {exc}"
        return

    # Initialize multi-turn chat session id if missing
    if not st.session_state.conversation_id:
        try:
            conv_resp = api_request("POST", "/conversations")
            if conv_resp.status_code == 201:
                st.session_state.conversation_id = conv_resp.json().get("session_id")
        except Exception as exc:
            st.warning(f"Could not create conversation session: {exc}")

check_backend_and_init_session()

# ── Header ────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div class="ka-header">
    <div class="ka-logo">⚓</div>
    <div>
        <div class="ka-title">KnowledgeAnchor</div>
        <div class="ka-subtitle">Enterprise Document Intelligence · Retrieval-Augmented Generation</div>
    </div>
    <div class="ka-badge">PHASE 4 · PRODUCTION</div>
</div>
""", unsafe_allow_html=True)

# ── Error Banner if API Offline ───────────────────────────────────────────────

if not st.session_state.system_healthy:
    err = getattr(st.session_state, "init_error", "Unknown connection error")
    st.error(f"""
**⚠️ Backend API Connection Failed**

{err}

**To troubleshoot:**
1. Ensure your backend FastAPI container/server is running at `{API_BASE_URL}`.
2. If running locally, check if `.env` has correct keys and uvicorn is running.
3. If running in Docker, wait 10-15 seconds for the backend DB to initialize.
    """)
    if st.button("🔄 Retry Connection"):
        st.rerun()
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="section-title">System Status</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("📄 Chunks", st.session_state.vector_chunks)
    with col2:
        st.metric("💬 Queries", st.session_state.query_count)

    st.metric("🪙 Tokens Used", f"{st.session_state.total_tokens:,}")

    # ── Upload Document ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">Upload Document</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="upload-hint">📂 Supports PDF, DOCX, and TXT · Max 50 MB</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        label="Choose a document",
        type=["pdf", "docx", "txt"],
        label_visibility="collapsed",
        key="file_uploader",
    )

    if uploaded_file is not None:
        if st.button("⚡ Index Document", use_container_width=True, key="btn_index"):
            file_bytes = uploaded_file.read()
            filename = uploaded_file.name

            with st.spinner(f"Uploading and indexing `{filename}`…"):
                try:
                    files = {"file": (filename, file_bytes)}
                    upload_resp = api_request("POST", "/upload", files=files)
                    if upload_resp.status_code in (200, 202):
                        st.success(
                            f"✅ **{filename}** accepted!\n\n"
                            f"Document has been queued for background indexing."
                        )
                        # Refresh health info to see if count updated (FastAPI bg task may take 1-2s)
                        st.rerun()
                    else:
                        st.error(f"❌ Upload failed: {upload_resp.json().get('detail', 'Unknown error')}")
                except Exception as exc:
                    st.error(f"❌ Unexpected error: {exc}")

    # ── Indexed Documents ─────────────────────────────────────────────────
    st.markdown('<div class="section-title">Indexed Documents</div>', unsafe_allow_html=True)

    sources = []
    try:
        docs_resp = api_request("GET", "/documents")
        if docs_resp.status_code == 200:
            sources = [doc["filename"] for doc in docs_resp.json().get("documents", [])]
    except Exception:
        pass

    if not sources:
        st.caption("No documents indexed yet.")
    else:
        for source in sources:
            ext = Path(source).suffix.lower()
            icon = {"pdf": "📕", "docx": "📘", ".txt": "📄"}.get(ext.lstrip("."), "📄")

            col_doc, col_del = st.columns([5, 1])
            with col_doc:
                st.markdown(
                    f'<div class="doc-item"><span class="doc-icon">{icon}</span>{source}</div>',
                    unsafe_allow_html=True,
                )
            with col_del:
                if st.button("🗑", key=f"del_{source}", help=f"Remove {source}"):
                    try:
                        del_resp = api_request("DELETE", f"/documents/{source}")
                        if del_resp.status_code == 200:
                            st.success(f"Removed `{source}`")
                            st.rerun()
                        else:
                            st.error(f"Delete failed: {del_resp.json().get('detail', 'Unknown error')}")
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")

    # ── Settings Summary ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">System Configuration</div>', unsafe_allow_html=True)
    st.caption(f"**API URL**: {API_BASE_URL}")
    st.caption(f"**Version**: {st.session_state.backend_version}")
    st.caption(f"**Conversation ID**: {st.session_state.conversation_id[:8] if st.session_state.conversation_id else 'N/A'}...")

    # ── Clear Chat ────────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True, key="btn_clear"):
        if st.session_state.conversation_id:
            try:
                api_request("DELETE", f"/conversations/{st.session_state.conversation_id}")
            except Exception:
                pass
        st.session_state.messages = []
        st.session_state.query_count = 0
        st.session_state.total_tokens = 0
        st.session_state.conversation_id = None
        st.rerun()

# ── Main Chat Area ────────────────────────────────────────────────────────────

# Empty state
if not st.session_state.messages:
    if st.session_state.vector_chunks <= 0:
        st.markdown("""
<div style="text-align:center; padding: 3rem 1rem; color: #4a5568;">
    <div style="font-size: 3.5rem; margin-bottom: 1rem;">📚</div>
    <div style="font-size: 1.2rem; font-weight: 600; color: #718096; margin-bottom: 0.5rem;">
        No documents indexed yet
    </div>
    <div style="font-size: 0.9rem; color: #4a5568;">
        Upload a PDF, DOCX, or TXT file using the sidebar to get started.
    </div>
</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
<div style="text-align:center; padding: 2rem 1rem; color: #4a5568;">
    <div style="font-size: 3rem; margin-bottom: 0.75rem;">💬</div>
    <div style="font-size: 1.1rem; font-weight: 600; color: #718096; margin-bottom: 0.5rem;">
        {st.session_state.vector_chunks:,} chunks ready · Ask a question below
    </div>
    <div style="font-size: 0.85rem; color: #4a5568;">
        Every answer will cite its source document and page number.
    </div>
</div>
        """, unsafe_allow_html=True)

# Render existing messages
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]
    sources = msg.get("sources", [])
    tokens = msg.get("tokens", 0)
    latency = msg.get("latency_ms", 0)
    rewritten_query = msg.get("rewritten_query", "")
    used_hybrid = msg.get("used_hybrid", False)
    used_reranking = msg.get("used_reranking", False)

    is_unknown = "cannot find this information" in content.lower()

    if role == "user":
        st.markdown(
            f'<div class="msg-user"><div class="msg-content">{content}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        msg_class = "msg-unknown" if is_unknown else "msg-assistant"
        prefix = "🔍 " if is_unknown else ""
        st.markdown(
            f'<div class="{msg_class}"><div class="msg-content">{prefix}{content}</div></div>',
            unsafe_allow_html=True,
        )

        # Stats
        stat_parts = []
        if tokens:
            stat_parts.append(f"🪙 {tokens} tokens")
        if latency:
            stat_parts.append(f"⏱️ {latency} ms")
        if used_hybrid:
            stat_parts.append("🔌 Hybrid Search")
        if used_reranking:
            stat_parts.append("🎯 Reranked")
        if rewritten_query and rewritten_query.lower() != content.lower():
            stat_parts.append(f"✍️ Rewritten: {rewritten_query[:40]}...")
        if sources:
            stat_parts.append(f"📎 {len(sources)} source(s)")

        if stat_parts:
            pills = "".join(f'<span class="stat-pill">{p}</span>' for p in stat_parts)
            st.markdown(f'<div class="stat-row">{pills}</div>', unsafe_allow_html=True)

        # Source citations
        if sources and not is_unknown:
            with st.expander(f"📎 View {len(sources)} Source Citation(s)", expanded=False):
                for i, src in enumerate(sources, 1):
                    meta = src.get("metadata", {})
                    citation = format_source_citation(meta)
                    snippet = truncate(src.get("content", ""), max_chars=300)

                    st.markdown(f"""
<div class="source-item">
    <div class="source-label">Source {i} · {citation}</div>
    <div class="source-snippet">{snippet}</div>
</div>
                    """, unsafe_allow_html=True)

# ── Chat Input ────────────────────────────────────────────────────────────────

if st.session_state.vector_chunks <= 0:
    st.chat_input("Upload a document first…", disabled=True, key="chat_input_disabled")
else:
    prompt = st.chat_input(
        placeholder="Ask anything about your documents…",
        key="chat_input",
    )

    if prompt:
        # Append user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Call RAG engine API
        with st.spinner("🔍 Searching documents and generating answer…"):
            try:
                payload = {
                    "question": prompt,
                    "conversation_id": st.session_state.conversation_id,
                }
                query_resp = api_request("POST", "/query", json=payload)

                if query_resp.status_code == 200:
                    data = query_resp.json()
                    answer = data["answer"]
                    tokens = data["tokens_used"]
                    latency = data["latency_ms"]
                    rewritten_query = data.get("rewritten_query", "")
                    used_hybrid = data.get("used_hybrid", False)
                    used_reranking = data.get("used_reranking", False)
                    sources_raw = data.get("sources", [])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources_raw,
                        "tokens": tokens,
                        "latency_ms": latency,
                        "rewritten_query": rewritten_query,
                        "used_hybrid": used_hybrid,
                        "used_reranking": used_reranking,
                    })
                    st.session_state.total_tokens += tokens
                    st.session_state.query_count += 1
                else:
                    detail = query_resp.json().get("detail", "Failed to query server")
                    st.error(f"❌ Query failed: {detail}")
            except Exception as exc:
                st.error(f"❌ Query failed: {exc}")

        st.rerun()
