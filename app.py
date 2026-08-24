"""
app.py
Streamlit front-end for a multi-document RAG application.

Run with:
    streamlit run app.py
"""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from rag_engine import VectorStore, ingest_file, generate_answer

load_dotenv()  # reads GROQ_API_KEY (and anything else) from a .env file if present

st.set_page_config(page_title="Multi-Doc RAG", page_icon="📚", layout="wide")

SUPPORTED_TYPES = ["pdf", "docx", "txt", "md"]


# --------------------------------------------------------------------------
# Session state initialization
# --------------------------------------------------------------------------

if "store" not in st.session_state:
    st.session_state.store = VectorStore(persist_dir="./chroma_db")

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": ..., "content": ...}

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()


# --------------------------------------------------------------------------
# Sidebar: document management
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("📚 Documents")

    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help=(
            "Free — no credit card required. Get one at console.groq.com "
            "(sign in, then API Keys → Create Key). Not stored anywhere except this session."
        ),
    )
    st.caption("🆓 Groq's free tier: no cost, rate-limited (~30 requests/min).")

    st.divider()

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        help="PDF, DOCX, TXT, or MD files",
    )

    col1, col2 = st.columns(2)
    with col1:
        chunk_size = st.number_input("Chunk size", min_value=200, max_value=4000, value=1000, step=100)
    with col2:
        chunk_overlap = st.number_input("Chunk overlap", min_value=0, max_value=1000, value=150, step=50)

    if st.button("Process documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Upload at least one file first.")
        else:
            progress = st.progress(0.0, text="Starting...")
            new_count = 0
            for i, uf in enumerate(uploaded_files):
                if uf.name in st.session_state.processed_files:
                    progress.progress((i + 1) / len(uploaded_files), text=f"Skipping {uf.name} (already processed)")
                    continue

                progress.progress((i + 1) / len(uploaded_files), text=f"Processing {uf.name}...")

                # Write to a temp file since our loaders work off disk paths
                suffix = os.path.splitext(uf.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uf.getvalue())
                    tmp_path = tmp.name

                try:
                    n_chunks = ingest_file(
                        tmp_path,
                        original_filename=uf.name,
                        store=st.session_state.store,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    st.session_state.processed_files.add(uf.name)
                    new_count += n_chunks
                except Exception as e:
                    st.error(f"Failed to process {uf.name}: {e}")
                finally:
                    os.unlink(tmp_path)

            progress.empty()
            if new_count:
                st.success(f"Added {new_count} chunks to the knowledge base.")

    st.divider()

    # Show currently indexed sources
    sources = st.session_state.store.list_sources()
    st.caption(f"**Indexed documents** ({len(sources)}) — {st.session_state.store.count()} chunks total")
    for src in sources:
        c1, c2 = st.columns([4, 1])
        c1.write(f"📄 {src}")
        if c2.button("🗑️", key=f"del-{src}", help=f"Remove {src}"):
            st.session_state.store.delete_source(src)
            st.session_state.processed_files.discard(src)
            st.rerun()

    if sources and st.button("Clear all documents", use_container_width=True):
        st.session_state.store.clear()
        st.session_state.processed_files.clear()
        st.rerun()

    st.divider()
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
        [
            "openai/gpt-oss-120b",   # strongest general-purpose free model
            "openai/gpt-oss-20b",    # lighter/faster, good if you hit rate limits
            "qwen/qwen3-32b",
        ],
        index=0,
        help="All models on Groq's free tier are $0 — you're only bound by rate limits, not cost.",
    )


# --------------------------------------------------------------------------
# Main chat interface
# --------------------------------------------------------------------------

st.title("📚 Multi-Document RAG")
st.caption("Upload documents in the sidebar, then ask questions grounded in their content.")

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources used"):
                for s in msg["sources"]:
                    st.markdown(f"**{s.source}** (chunk {s.chunk_index}, distance {s.distance:.3f})")
                    st.text(s.text[:400] + ("..." if len(s.text) > 400 else ""))

question = st.chat_input("Ask a question about your documents...")

if question:
    if not api_key:
        st.error("Add your free Groq API key in the sidebar first (get one at console.groq.com).")
    elif st.session_state.store.count() == 0:
        st.error("Upload and process at least one document first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages..."):
                retrieved = st.session_state.store.query(question, n_results=n_results)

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
                        api_key=api_key,
                        model=model,
                        chat_history=history,
                    )
                except Exception as e:
                    err_str = str(e)
                    if "rate_limit" in err_str.lower() or "429" in err_str:
                        answer = (
                            "⏳ Groq's free-tier rate limit was hit. Wait a minute and try again, "
                            "or switch to a lighter model (e.g. openai/gpt-oss-20b) in the sidebar."
                        )
                    elif "model_not_found" in err_str.lower() or "404" in err_str:
                        answer = (
                            "⚠️ That model isn't available on Groq right now (models get deprecated "
                            "periodically). Pick a different one from the Model dropdown in the sidebar."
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