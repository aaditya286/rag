# Multi-Document RAG App (100% Free Stack)

A Streamlit application that lets you upload multiple documents (PDF, DOCX, TXT, MD),
indexes them into a local vector database, and answers questions grounded in their
content — using only free components, end to end.

## Why this is free

| Component | Tool | Cost |
|---|---|---|
| Embeddings | `sentence-transformers` (runs locally) | $0 — no API calls |
| Vector store | ChromaDB (local folder on disk) | $0 — no hosted service |
| Answer generation | Groq API (`llama-3.3-70b-versatile` etc.) | $0 — free tier, no credit card |

Groq's free tier has **no per-token charge and no credits system** — it's gated
purely by rate limits (roughly 30 requests/minute and ~1,000 requests/day per
model, reset daily). For personal or small-scale use, you'll likely never hit
those caps. If you do, the app tells you and suggests switching to a lighter
model or waiting a minute.

## How it works

1. **Upload** — drop in multiple documents via the sidebar.
2. **Chunk & embed** — each document is split into overlapping text chunks and
   embedded locally using `sentence-transformers` (`all-MiniLM-L6-v2`).
3. **Store** — chunks and embeddings are persisted to a local ChromaDB database
   (`./chroma_db`), so your indexed documents survive app restarts.
4. **Retrieve & generate** — when you ask a question, the app embeds your
   query, retrieves the most relevant chunks across *all* uploaded documents,
   and sends them to a free Groq-hosted model as context. The model answers
   using only that context and cites which document(s) it drew from.

## Setup

```bash
pip install -r requirements.txt
```

The first run will download the local embedding model (~90MB), which requires
internet access once; after that it's cached locally.

## Get a free Groq API key

1. Go to [console.groq.com](https://console.groq.com) and sign in (Google/GitHub/email — no credit card).
2. Go to **API Keys** → **Create API Key**.
3. Copy the key — you'll paste it into the app's sidebar, or set it as an
   environment variable:

```bash
export GROQ_API_KEY=gsk_...
streamlit run app.py
```

## Running

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

## Usage

1. Upload one or more documents in the sidebar and click **Process documents**.
2. Wait for the "Added N chunks to the knowledge base" confirmation.
3. Ask questions in the chat box at the bottom — answers are grounded in your
   documents, and you can expand **Sources used** under each answer to see
   exactly which chunks were retrieved.
4. Remove individual documents or clear the whole knowledge base from the
   sidebar at any time.

## Configuration knobs (in the sidebar)

- **Chunk size / overlap** — controls how documents are split. Smaller chunks
  give more precise retrieval but less context per chunk; larger chunks give
  more context but less precision. 1000 chars / 150 overlap is a reasonable
  default for most prose documents.
- **Chunks to retrieve per question** — how many chunks get sent to the model
  as context per question. Fewer chunks = fewer tokens per request = less
  likely to bump into Groq's per-minute token limit.
- **Model** — all options are free on Groq:
  - `llama-3.3-70b-versatile` — best overall quality, good default
  - `llama-3.1-8b-instant` — fastest, lightest, best if you're hitting rate limits
  - `openai/gpt-oss-120b` — larger open-weight alternative
  - `qwen/qwen3-32b` — another solid open-weight option

## Staying within the free tier

- If you see a rate-limit message, wait ~60 seconds or switch to
  `llama-3.1-8b-instant`, which has lighter limits.
- Keep "chunks to retrieve" lower (3–5) for shorter questions — this reduces
  tokens per request and helps you stay under the per-minute token cap.
- Rate limits apply per Groq account, not per API key — creating multiple
  keys under the same account won't increase your quota.

## Notes & limitations

- This is a single-user, local-first setup — the vector DB is a local folder,
  not a hosted service.
- Groq only serves open-weight models (Llama, Qwen, GPT-OSS, etc.) — there's
  no proprietary model option through Groq specifically, but quality on RAG
  Q&A tasks is strong, especially with `llama-3.3-70b-versatile`.
- Very large PDFs (hundreds of pages) will take a while to embed on first
  ingestion since embedding runs on CPU by default. If you have a GPU
  available, `sentence-transformers` will use it automatically.
- Scanned/image-only PDFs won't extract text via `pypdf` — you'd need OCR
  (e.g. `pytesseract`) added to the pipeline for those.
- No conversation persistence between app restarts — chat history resets, but
  the underlying document index does not (it's on disk in `./chroma_db`).

## File structure

```
rag_app/
├── app.py           # Streamlit UI
├── rag_engine.py    # Document loading, chunking, vector store, generation
├── requirements.txt
└── README.md
```