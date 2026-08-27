"""
app.py
Streamlit front-end for a multi-document RAG application.

This file is presentation only. All retrieval/generation logic lives in
rag_engine.py and is called here exactly as before — styling and layout change,
behaviour does not.

The Groq API key is read from the environment (a local .env file), never from a
UI field, so it is not exposed in the interface.

Run with:
    streamlit run app.py
"""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from rag_engine import VectorStore, ingest_file, generate_answer

load_dotenv()  # reads GROQ_API_KEY (and GROQ_MODEL) from a local .env file

# The key comes only from the environment / .env — it is never rendered in the UI.
API_KEY = os.environ.get("GROQ_API_KEY", "").strip()

st.set_page_config(
    page_title="Rag application",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

SUPPORTED_TYPES = ["pdf", "docx", "txt", "md"]

# Small inline-SVG marks used instead of emojis.
LOGO_SVG = (
    '<svg viewBox="0 0 24 24" fill="#fff" aria-hidden="true">'
    '<path d="M12 2l2.35 6.9L21 11l-6.65 2.1L12 20l-2.35-6.9L3 11l6.65-2.1z"/></svg>'
)
HEADER_SVG = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#1e93e6" stroke-width="1.7" '
    'stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">'
    '<path d="M12 3l8 4-8 4-8-4 8-4z"/><path d="M4 12l8 4 8-4"/><path d="M4 17l8 4 8-4"/></svg>'
)
DOC_SVG = (
    '<svg class="doc-ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">'
    '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>'
)


# --------------------------------------------------------------------------
# Styling — a modern, elegant chatbot UI (dark sidebar, clean workspace,
# blue accents, soft depth, subtle motion). Injected as CSS.
#
# IMPORTANT: the base-font rule deliberately excludes Material icon elements so
# it never clobbers Streamlit's icon font (expander arrows, the sidebar collapse
# control, chat avatars). Overriding those made icons render as raw ligature
# text like "keyboard_arrow_right".
# --------------------------------------------------------------------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* Base font everywhere EXCEPT Material icon glyphs. */
[data-testid="stAppViewContainer"] *:not([class*="material-symbols"]):not([class*="material-icons"]):not([data-testid="stIconMaterial"]),
[data-testid="stSidebar"] *:not([class*="material-symbols"]):not([class*="material-icons"]):not([data-testid="stIconMaterial"]) {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* ---- page backdrop: soft, elegant gradient ---- */
[data-testid="stAppViewContainer"] {
    background: radial-gradient(1100px 560px at 72% -12%, #eaf2fc 0%, #e9eef7 46%, #e5eaf3 100%);
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stStatusWidget"], [data-testid="stDecoration"] { visibility: hidden; }
[data-testid="stSidebarControl"] { visibility: visible !important; }

/* ---- main workspace: floating white card with depth + entrance ---- */
[data-testid="stMainBlockContainer"] {
    background: #ffffff;
    border-radius: 22px;
    padding: 1.5rem 2.6rem 7rem 2.6rem;
    margin: 0.7rem 0.7rem 0.7rem 0;
    box-shadow: 0 18px 50px rgba(23, 48, 92, 0.10), 0 2px 8px rgba(23, 48, 92, 0.05);
    max-width: 1000px;
    animation: rise .5s cubic-bezier(.22,.61,.36,1) both;
}

@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes fadeInUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

/* ================= SIDEBAR ================= */
[data-testid="stSidebar"] {
    background:
        radial-gradient(420px 220px at 20% -8%, rgba(30,147,230,.16) 0%, rgba(30,147,230,0) 60%),
        #0d1014;
    border-right: 1px solid #1b2027;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
[data-testid="stSidebar"] * { color: #d7dbe1; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #d7dbe1; }

.brand { display: flex; align-items: center; gap: 11px; padding: 2px 4px 16px 4px; }
.brand .logo {
    display: inline-flex; align-items: center; justify-content: center;
    width: 32px; height: 32px; border-radius: 10px;
    background: linear-gradient(135deg, #46c0f7, #1a86df);
    box-shadow: 0 6px 16px rgba(30, 147, 230, 0.45);
}
.brand .logo svg { width: 17px; height: 17px; }
.brand-name {
    font-size: 19px; font-weight: 800; letter-spacing: .2px;
    background: linear-gradient(90deg, #ffffff, #a9d4f4);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.side-label {
    color: #667085; font-size: 11px; font-weight: 700;
    letter-spacing: 0.16em; margin: 18px 6px 9px 6px;
}
.side-empty { color: #5d6470; font-size: 13px; font-style: italic; padding: 6px 8px; }

.doc-item {
    display: flex; align-items: center; gap: 9px;
    background: #14181f; border: 1px solid #232a34; border-radius: 11px;
    padding: 9px 11px; font-size: 13px; color: #cfd4db;
    transition: border-color .18s ease, background .18s ease, transform .18s ease;
}
.doc-item:hover { border-color: #2f6f9e; background: #171e27; transform: translateX(2px); }
.doc-item .doc-ic { width: 15px; height: 15px; color: #6fa6cf; flex: 0 0 auto; }
.doc-item .doc-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

.profile {
    display: flex; align-items: center; gap: 11px;
    margin-top: 24px; padding: 13px 10px; border-top: 1px solid #1c2129;
}
.profile .pava {
    width: 35px; height: 35px; border-radius: 50%;
    background: linear-gradient(135deg, #46c0f7, #1a86df);
    color: #fff; font-weight: 700; font-size: 14px;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 4px 12px rgba(30,147,230,.4);
}
.profile .pname { font-size: 13px; font-weight: 600; color: #eef1f5; }
.profile .pmail { font-size: 11px; color: #667085; }

/* ---- buttons ---- */
.stButton > button { transition: transform .16s ease, box-shadow .18s ease, filter .18s ease, border-color .18s ease; }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, #46c0f7, #1a86df);
    color: #fff; border: none; border-radius: 12px; font-weight: 600;
    box-shadow: 0 6px 18px rgba(30, 147, 230, 0.32);
}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-1px); filter: brightness(1.04);
    box-shadow: 0 10px 24px rgba(30, 147, 230, 0.42);
}
.stButton > button[kind="primary"]:active, button[data-testid="stBaseButton-primary"]:active { transform: translateY(0); }

[data-testid="stSidebar"] .stButton > button[kind="secondary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
    background: #161b22; color: #cdd2d9; border: 1px solid #262d38; border-radius: 10px;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    border-color: #46c0f7; color: #fff; transform: translateY(-1px);
}

/* ---- expanders ---- */
[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background: #12161c; border: 1px solid #232a34; border-radius: 12px;
    transition: border-color .18s ease;
}
[data-testid="stSidebar"] [data-testid="stExpander"] details:hover { border-color: #2f6f9e; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { color: #cfd4db; }

/* ================= MAIN HEADER ================= */
.app-head { display: flex; align-items: center; gap: 13px; }
.app-head .ava {
    width: 44px; height: 44px; border-radius: 13px;
    background: linear-gradient(135deg, #eaf4fb, #d4ecfb);
    display: flex; align-items: center; justify-content: center;
    box-shadow: inset 0 0 0 1px rgba(30,147,230,.14);
}
.app-head .ava svg { width: 23px; height: 23px; }
.app-head .hname {
    font-size: 19px; font-weight: 800; line-height: 1.15; letter-spacing: .2px;
    background: linear-gradient(90deg, #0f1b2d 0%, #1e5b8e 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.app-head .hmail { font-size: 12.5px; color: #8a93a3; margin-top: 2px; }
.head-rule { border: none; height: 1px; background: linear-gradient(90deg, #e7ecf3, rgba(231,236,243,0)); margin: 1rem 0 .5rem; }

/* ---- empty-state hero ---- */
.hero { text-align: center; margin: 7vh 0 1.7rem; animation: fadeInUp .5s ease both; }
.hero-title {
    font-size: 35px; font-weight: 800; line-height: 1.3;
    background: linear-gradient(90deg, #0f1b2d, #1e5b8e);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero-sub { color: #8a93a3; font-size: 14px; margin-top: 10px; }

/* ---- file uploader as an elegant dashed dropzone ---- */
[data-testid="stMainBlockContainer"] [data-testid="stFileUploader"] { max-width: 720px; margin: 0 auto; }
[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(180deg, #f5fbff, #eef7ff);
    border: 2px dashed #a9d5f5; border-radius: 18px; padding: 42px 24px;
    transition: border-color .2s ease, background .2s ease;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: #46c0f7; background: #eaf6ff; }
[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(90deg, #46c0f7, #1a86df) !important;
    color: #fff !important; border: none !important; border-radius: 10px !important;
}

/* ================= CHAT ================= */
[data-testid="stChatMessage"] {
    border-radius: 16px; padding: 13px 17px; margin-bottom: 11px;
    border: 1px solid #eef1f5; background: #f6f8fc;
    box-shadow: 0 3px 12px rgba(23, 48, 92, 0.05);
    animation: fadeInUp .32s ease both;
}
/* Role-tinted bubbles. Streamlit exposes no stable role attribute, so each
   message emits a hidden .rolemark-* marker and we tint via :has(). The
   marker's own container is hidden so it adds no layout space. */
[data-testid="stChatMessage"] [data-testid="stElementContainer"]:has(.rolemark-user),
[data-testid="stChatMessage"] [data-testid="stElementContainer"]:has(.rolemark-assistant) { display: none !important; }
[data-testid="stChatMessage"]:has(.rolemark-assistant) {
    background: linear-gradient(180deg, #f0f8fe, #e9f4fd); border-color: #d8eaf8;
}
[data-testid="stChatMessage"]:has(.rolemark-user) { background: #ffffff; border-color: #e9edf3; }

/* ---- chat input: glassy rounded pill with focus ring ---- */
[data-testid="stBottom"] { background: transparent; }
[data-testid="stChatInput"] {
    border-radius: 30px !important; border: 1px solid #e2e8f1 !important;
    background: rgba(255, 255, 255, 0.88) !important; backdrop-filter: blur(8px);
    box-shadow: 0 10px 28px rgba(23, 48, 92, 0.10); padding: 2px 6px;
    transition: border-color .2s ease, box-shadow .2s ease;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #8cc6f0 !important;
    box-shadow: 0 0 0 4px rgba(46, 155, 240, 0.16), 0 10px 28px rgba(23, 48, 92, 0.12);
}
[data-testid="stChatInput"] > div { border-radius: 26px !important; background: transparent !important; }
[data-testid="stChatInput"] textarea { background: transparent; }
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, #46c0f7, #1a86df) !important;
    border-radius: 50% !important; color: #fff !important; transition: transform .16s ease;
}
[data-testid="stChatInput"] button:hover { transform: scale(1.06); }
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Session state initialization
# --------------------------------------------------------------------------

if "store" not in st.session_state:
    st.session_state.store = VectorStore(persist_dir="./chroma_db")

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": ..., "content": ...}

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

store = st.session_state.store

# Available models — env override first, then verified Groq fallbacks (unchanged).
default_model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
available_models = [
    default_model,
    "openai/gpt-oss-120b",  # strongest general model
    "openai/gpt-oss-20b",   # lighter / faster
    "qwen/qwen3.8-27b",     # alternative
]
seen = set()
unique_models = []
for _m in available_models:
    if _m and _m not in seen:
        seen.add(_m)
        unique_models.append(_m)


# --------------------------------------------------------------------------
# Helper: ingest uploaded files (same logic as before, shared by both upload
# entry points — the empty-state hero and the sidebar "Add documents" panel).
# --------------------------------------------------------------------------

def process_uploads(files, chunk_size, chunk_overlap):
    if not files:
        st.toast("Upload at least one file first.")
        return 0
    new_count = 0
    for uf in files:
        if uf.name in st.session_state.processed_files:
            continue
        # Write to a temp file since our loaders work off disk paths.
        suffix = os.path.splitext(uf.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            n_chunks = ingest_file(
                tmp_path,
                original_filename=uf.name,
                store=store,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            st.session_state.processed_files.add(uf.name)
            new_count += n_chunks
        except Exception as e:
            st.error(f"Failed to process {uf.name}: {e}")
        finally:
            os.unlink(tmp_path)
    if new_count:
        st.toast(f"Added {new_count} chunks to the knowledge base.")
    return new_count


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        f'<div class="brand"><span class="logo">{LOGO_SVG}</span>'
        f'<span class="brand-name">Rag application</span></div>',
        unsafe_allow_html=True,
    )

    if st.button("New Chat", type="primary", use_container_width=True, key="new_chat", icon=":material/add:"):
        st.session_state.messages = []
        st.rerun()

    # Settings — defined here (runs before main content) so chunk size/overlap,
    # retrieval count and model are available everywhere they're needed. Tucked
    # into an expander to keep the sidebar clean; every control is preserved.
    with st.expander("Settings"):
        cs, co = st.columns(2)
        with cs:
            chunk_size = st.number_input("Chunk size", min_value=200, max_value=4000, value=1000, step=100)
        with co:
            chunk_overlap = st.number_input("Chunk overlap", min_value=0, max_value=1000, value=150, step=50)
        n_results = st.slider(
            "Chunks to retrieve per question",
            min_value=1,
            max_value=20,
            value=10,
            help=(
                "Acts as a floor, not a ceiling: the app always guarantees at least "
                "one relevant chunk from every indexed document, then fills the rest "
                "of this budget with the best overall matches."
            ),
        )
        model = st.selectbox(
            "Model (all free on Groq)",
            unique_models,
            index=0,
            help="All models on Groq's free tier are $0 — you're only bound by rate limits, not cost.",
        )

    # Indexed documents
    st.markdown('<div class="side-label">DOCUMENTS</div>', unsafe_allow_html=True)
    sources = store.list_sources()
    if sources:
        for src in sources:
            c1, c2 = st.columns([5, 1])
            c1.markdown(
                f'<div class="doc-item">{DOC_SVG}<span class="doc-name">{src}</span></div>',
                unsafe_allow_html=True,
            )
            if c2.button(":material/close:", key=f"del-{src}", help=f"Remove {src}"):
                store.delete_source(src)
                st.session_state.processed_files.discard(src)
                st.rerun()
        st.caption(f"{len(sources)} document(s) · {store.count()} chunks")

        with st.expander("Add documents"):
            more = st.file_uploader(
                "Upload documents",
                type=SUPPORTED_TYPES,
                accept_multiple_files=True,
                key="up_side",
                label_visibility="collapsed",
            )
            if st.button("Process", type="primary", use_container_width=True, key="proc_side"):
                process_uploads(more, chunk_size, chunk_overlap)
                st.rerun()

        if st.button("Clear all documents", use_container_width=True, key="clear_all", icon=":material/delete_sweep:"):
            store.clear()
            st.session_state.processed_files.clear()
            st.rerun()
    else:
        st.markdown('<div class="side-empty">No documents yet</div>', unsafe_allow_html=True)

    # Profile card (decorative footer)
    st.markdown(
        '<div class="profile">'
        '<div class="pava">U</div>'
        '<div><div class="pname">Local User</div>'
        '<div class="pmail">on-device embeddings · Groq</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Main workspace
# --------------------------------------------------------------------------

head_l, head_r = st.columns([6, 1.5])
with head_l:
    st.markdown(
        f'<div class="app-head"><div class="ava">{HEADER_SVG}</div>'
        f'<div><div class="hname">Multi-Document RAG</div>'
        f'<div class="hmail">Grounded answers from your documents</div></div></div>',
        unsafe_allow_html=True,
    )
with head_r:
    if st.button("Give feedback", key="feedback"):
        st.toast("Thanks — we'd love to hear what to improve.")

st.markdown('<hr class="head-rule">', unsafe_allow_html=True)

# Non-blocking notice if the key is missing from .env (never a UI input field).
if not API_KEY:
    st.warning(
        "No Groq API key found. Add **GROQ_API_KEY** to a `.env` file next to `app.py` "
        "(see `.env.example`), then restart the app. You can still upload and manage "
        "documents; answering questions needs the key."
    )

if store.count() == 0:
    # Empty state: the upload hero.
    st.markdown(
        '<div class="hero">'
        '<div class="hero-title">Please Upload the Documents<br>Before you ask Rag</div>'
        '<div class="hero-sub">Drag and drop or browse files (PDF, DOCX, TXT, MD) to build your knowledge base.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    up = st.file_uploader(
        "Upload documents",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        key="up_main",
        label_visibility="collapsed",
    )
    _, mid, _ = st.columns([2, 1.2, 2])
    with mid:
        if st.button("Process documents", type="primary", use_container_width=True, key="proc_main"):
            process_uploads(up, chunk_size, chunk_overlap)
            st.rerun()
else:
    # Render existing chat history.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(f'<span class="rolemark-{msg["role"]}"></span>', unsafe_allow_html=True)
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("Sources used"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s.source}** (chunk {s.chunk_index}, distance {s.distance:.3f})")
                        st.text(s.text[:400] + ("..." if len(s.text) > 400 else ""))

# Chat input (always available; guarded in the handler, exactly as before).
question = st.chat_input("Type a message to Rag…")

if question:
    if not API_KEY:
        st.error("No Groq API key configured. Add GROQ_API_KEY to your .env file and restart the app.")
    elif store.count() == 0:
        st.error("Upload and process at least one document first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown('<span class="rolemark-user"></span>', unsafe_allow_html=True)
            st.markdown(question)

        with st.chat_message("assistant"):
            st.markdown('<span class="rolemark-assistant"></span>', unsafe_allow_html=True)
            with st.spinner("Retrieving relevant passages..."):
                retrieved = store.query(question, n_results=n_results)

            with st.spinner("Generating answer..."):
                # Keep prior turns as plain text history (without the injected
                # context blocks) so the model has conversational continuity.
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                    if m["role"] in ("user", "assistant")
                ]
                try:
                    answer = generate_answer(
                        question=question,
                        retrieved_chunks=retrieved,
                        api_key=API_KEY,
                        model=model,
                        chat_history=history,
                    )
                except Exception as e:
                    err_str = str(e)
                    if "rate_limit" in err_str.lower() or "429" in err_str:
                        answer = (
                            "Groq's free-tier rate limit was hit. Wait a minute and try again, "
                            "or switch to a different model in Settings."
                        )
                    elif "model_not_found" in err_str.lower() or "404" in err_str or "decommissioned" in err_str.lower():
                        answer = (
                            "That model isn't available on Groq right now (models get deprecated "
                            "periodically). Pick a different one from the Model dropdown in Settings."
                        )
                    else:
                        answer = f"Error calling the Groq API: {e}"

            st.markdown(answer)
            if retrieved:
                with st.expander("Sources used"):
                    for s in retrieved:
                        st.markdown(f"**{s.source}** (chunk {s.chunk_index}, distance {s.distance:.3f})")
                        st.text(s.text[:400] + ("..." if len(s.text) > 400 else ""))

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": retrieved}
        )
