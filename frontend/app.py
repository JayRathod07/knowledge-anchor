"""
frontend/app.py
────────────────
KnowledgeAnchor — Premium Streamlit Chat Interface

Phase 1 UI Features:
  • Document upload panel (PDF, DOCX, TXT) with indexing feedback
  • Full conversational chat interface with message history
  • Expandable source citation panel for every answer
  • "I don't know" detection with a distinct visual style
  • Token usage tracker in the sidebar
  • Indexed document list with delete capability
  • Responsive dark-mode design with custom CSS
"""

import asyncio
import os
import sys
from pathlib import Path
from typing import List

import streamlit as st

# ── Path Setup ────────────────────────────────────────────────────────────────
# Allow imports from the project root even when launched from /frontend
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.services.chunker import ChunkingService
from app.services.parser import DocumentParseError, UnsupportedFileTypeError, get_parser
from app.services.rag_engine import ChatMessage, RAGEngine
from app.services.vector_store import VectorStore, VectorStoreError
from app.utils.helpers import (
    cleanup_temp_file,
    format_source_citation,
    save_temp_file,
    setup_logging,
    truncate,
    validate_file_size,
)

setup_logging()

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KnowledgeAnchor — Document Intelligence",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "KnowledgeAnchor: Enterprise RAG System — Phase 1",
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
        "indexed_docs": [],       # List[str] — filenames indexed this session
        "services_ready": False,  # bool — True once settings loaded OK
        "vector_store": None,
        "rag_engine": None,
        "chunker": None,
        "settings": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_state()


# ── Service Initialisation ────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_services():
    """
    Initialise and cache all backend services.

    Using @st.cache_resource means these are created once per process,
    not once per Streamlit rerun — critical for ChromaDB and OpenAI clients.
    """
    try:
        settings = get_settings()
        # Ensure data directories exist
        Path(settings.VECTOR_DB_PATH).mkdir(parents=True, exist_ok=True)
        Path("data/raw").mkdir(parents=True, exist_ok=True)

        vector_store = VectorStore(
            db_path=settings.VECTOR_DB_PATH,
            collection_name=settings.COLLECTION_NAME,
            openai_api_key=settings.OPENAI_API_KEY,
            embedding_model=settings.EMBEDDING_MODEL,
        )
        chunker = ChunkingService(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        rag_engine = RAGEngine(
            vector_store=vector_store,
            openai_api_key=settings.OPENAI_API_KEY,
            llm_model=settings.LLM_MODEL,
            top_k=settings.TOP_K_RETRIEVAL,
        )
        return settings, vector_store, chunker, rag_engine, None  # None = no error

    except Exception as exc:
        return None, None, None, None, str(exc)


# Load services and store in session state
if not st.session_state.services_ready:
    settings, vs, chunker, rag, error = load_services()
    if error:
        st.session_state.services_ready = False
        st.session_state.init_error = error
    else:
        st.session_state.settings = settings
        st.session_state.vector_store = vs
        st.session_state.chunker = chunker
        st.session_state.rag_engine = rag
        st.session_state.services_ready = True
        st.session_state.init_error = None


# ── Header ────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="ka-header">
    <div class="ka-logo">⚓</div>
    <div>
        <div class="ka-title">KnowledgeAnchor</div>
        <div class="ka-subtitle">Enterprise Document Intelligence · Retrieval-Augmented Generation</div>
    </div>
    <div class="ka-badge">PHASE 1 · MVP</div>
</div>
""", unsafe_allow_html=True)

# ── Error Banner ──────────────────────────────────────────────────────────────

if not st.session_state.services_ready:
    err = getattr(st.session_state, "init_error", "Unknown error")
    st.error(f"""
**⚠️ Initialisation Failed**

{err}

**To fix this:**
1. Copy `.env.example` to `.env` in the project root.
2. Add your OpenAI API key: `OPENAI_API_KEY=sk-...`
3. Restart the Streamlit server.
    """)
    st.stop()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    # ── Logo & Status ─────────────────────────────────────────────────────
    st.markdown('<div class="section-title">System Status</div>', unsafe_allow_html=True)

    vs: VectorStore = st.session_state.vector_store
    total_chunks = vs.total_chunks

    col1, col2 = st.columns(2)
    with col1:
        st.metric("📄 Chunks", total_chunks)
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
            suffix = Path(filename).suffix.lower()

            with st.spinner(f"Processing `{filename}`…"):
                tmp_path = None
                try:
                    # Validate
                    validate_file_size(file_bytes)

                    # Save to temp file
                    tmp_path = save_temp_file(file_bytes, suffix)

                    # Parse
                    parser = get_parser(tmp_path)
                    raw_chunks = parser.parse(tmp_path)

                    if not raw_chunks:
                        st.warning("⚠️ No text could be extracted from this document.")
                    else:
                        # Chunk
                        chunker: ChunkingService = st.session_state.chunker
                        text_chunks = chunker.chunk(raw_chunks)

                        # Store in vector DB
                        vs: VectorStore = st.session_state.vector_store
                        count = vs.add_chunks(text_chunks)

                        if filename not in st.session_state.indexed_docs:
                            st.session_state.indexed_docs.append(filename)

                        st.success(
                            f"✅ **{filename}** indexed!\n\n"
                            f"Pages/sections: **{len(raw_chunks)}** → "
                            f"Chunks: **{count}**"
                        )

                except UnsupportedFileTypeError as exc:
                    st.error(f"❌ Unsupported type: {exc}")
                except DocumentParseError as exc:
                    st.error(f"❌ Parse error: {exc}")
                except ValueError as exc:
                    st.error(f"❌ Validation error: {exc}")
                except VectorStoreError as exc:
                    st.error(f"❌ Storage error: {exc}")
                except Exception as exc:
                    st.error(f"❌ Unexpected error: {exc}")
                finally:
                    if tmp_path:
                        cleanup_temp_file(tmp_path)

    # ── Indexed Documents ─────────────────────────────────────────────────
    st.markdown('<div class="section-title">Indexed Documents</div>', unsafe_allow_html=True)

    try:
        sources = vs.list_sources()
    except Exception:
        sources = []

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
                        deleted = vs.delete_by_source(source)
                        st.success(f"Removed {deleted} chunk(s) for `{source}`")
                        st.rerun()
                    except VectorStoreError as exc:
                        st.error(f"Delete failed: {exc}")

    # ── Settings Summary ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">Configuration</div>', unsafe_allow_html=True)
    cfg = st.session_state.settings
    st.caption(f"**Model**: {cfg.LLM_MODEL}")
    st.caption(f"**Embedding**: {cfg.EMBEDDING_MODEL}")
    st.caption(f"**Chunk size**: {cfg.CHUNK_SIZE} chars · overlap {cfg.CHUNK_OVERLAP}")
    st.caption(f"**Top-K retrieval**: {cfg.TOP_K_RETRIEVAL}")

    # ── Clear Chat ────────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True, key="btn_clear"):
        st.session_state.messages = []
        st.session_state.query_count = 0
        st.session_state.total_tokens = 0
        st.rerun()


# ── Main Chat Area ────────────────────────────────────────────────────────────

# Empty state
if not st.session_state.messages:
    if vs.total_chunks == 0:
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
        {vs.total_chunks:,} chunks ready · Ask a question below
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

if vs.total_chunks == 0:
    st.chat_input("Upload a document first…", disabled=True, key="chat_input_disabled")
else:
    prompt = st.chat_input(
        placeholder="Ask anything about your documents…",
        key="chat_input",
    )

    if prompt:
        # Append user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Build conversation history for multi-turn context
        history: List[ChatMessage] = []
        for m in st.session_state.messages[:-1]:  # exclude the just-added message
            if m["role"] in ("user", "assistant"):
                history.append(ChatMessage(role=m["role"], content=m["content"]))

        # Call RAG engine
        with st.spinner("🔍 Searching documents and generating answer…"):
            try:
                rag: RAGEngine = st.session_state.rag_engine
                response = asyncio.run(
                    rag.query(question=prompt, conversation_history=history)
                )

                answer = response.answer
                tokens = response.tokens_used
                sources_raw = [
                    {"content": s.content, "metadata": s.metadata, "distance": s.distance}
                    for s in response.sources
                ]

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources_raw,
                    "tokens": tokens,
                })
                st.session_state.total_tokens += tokens
                st.session_state.query_count += 1

            except ValueError as exc:
                st.error(f"❌ Invalid input: {exc}")
            except VectorStoreError as exc:
                st.error(f"❌ Search failed: {exc}")
            except Exception as exc:
                st.error(f"❌ Generation failed: {exc}")

        st.rerun()
