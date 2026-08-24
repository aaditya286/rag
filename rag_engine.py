"""
rag_engine.py
Core RAG (Retrieval-Augmented Generation) logic:
  - Document loading (PDF, DOCX, TXT)
  - Chunking with overlap
  - Local embeddings via sentence-transformers (free, runs on your machine)
  - Vector storage/search via ChromaDB (free, local)
  - Answer generation via the Groq API (free tier, no credit card required)

Groq exposes an OpenAI-compatible endpoint, so we use the `openai` client
pointed at Groq's base URL rather than a Groq-specific SDK.
"""

import os
import re
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
import docx
from openai import OpenAI

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Groq's free tier caps a single request at 8,000 tokens per minute, counting
# the prompt plus `max_tokens` — so the answer budget has to be whatever is
# left after the context block, not a fixed constant.
GROQ_FREE_TIER_TPM = 8000
TPM_SAFETY_MARGIN = 800
MIN_ANSWER_TOKENS = 512

# How much of that per-request budget the retrieved context may occupy. The
# rest is left for the answer, which for table-style questions ("list all the
# marks from every semester") is easily as long as the context itself.
MAX_CONTEXT_TOKENS = 3000

# Prior turns are replayed for continuity, but a couple of long tabular answers
# would otherwise consume the whole request budget on their own.
MAX_HISTORY_MESSAGES = 4
MAX_HISTORY_CHARS = 800


def _estimate_tokens(text: str) -> int:
    """
    Rough character-based token estimate. Deliberately pessimistic (3 chars per
    token rather than the usual ~4): the tabular, number-heavy text this app
    ingests tokenizes far denser than prose, and underestimating here means the
    request is rejected outright for exceeding the per-minute token limit.
    """
    return -(-len(text) // 3)


def _answer_token_budget(prompt_text: str) -> int:
    """
    Largest `max_tokens` that keeps prompt + completion under the free-tier
    per-request limit. Long tabular answers (every subject's marks across six
    semesters) need every token available, and gpt-oss reasoning tokens are
    billed against the same budget, so squeeze out as much as fits.
    """
    remaining = GROQ_FREE_TIER_TPM - TPM_SAFETY_MARGIN - _estimate_tokens(prompt_text)
    return max(MIN_ANSWER_TOKENS, remaining)


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------

@dataclass
class Chunk:
    id: str
    text: str
    source: str          # original filename
    chunk_index: int
    metadata: Dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    distance: float


# --------------------------------------------------------------------------
# Document loading
# --------------------------------------------------------------------------

def load_pdf(filepath: str) -> str:
    reader = PdfReader(filepath)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


def load_docx(filepath: str) -> str:
    document = docx.Document(filepath)
    paragraphs = [p.text for p in document.paragraphs]
    # Also pull text out of tables, since they're common in reports
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text:
                    paragraphs.append(cell.text)
    return "\n".join(paragraphs)


def load_txt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_document(filepath: str) -> str:
    """Dispatch to the right loader based on file extension."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        return load_pdf(filepath)
    elif ext == ".docx":
        return load_docx(filepath)
    elif ext in (".txt", ".md"):
        return load_txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# Section headings that mark the start of trailing, speculative, or
# navigational content in result-checker style PDFs (e.g. VTU results
# pages exported to PDF). Real results always appear before these
# sections in the documents this app has been tested against — anything
# from the first matching marker onward is estimate/social/footer noise
# that hurts retrieval more than it helps, since its prose-like phrasing
# tends to out-compete genuine tabular data in semantic search.
#
# IMPORTANT: these markers must be specific enough that they can't collide
# with short link/button text that appears *earlier* on the page (e.g. a
# "View Revaluation Estimate" link sitting right under the SGPA summary,
# well before the actual results table). Using the bare phrase
# "Revaluation Estimate" as a marker previously caused exactly that bug —
# it matched the early link text and truncated the entire results table
# along with it. The full disclaimer sentence below only appears at the
# start of the actual noise section, never as a short link label.
TRAILING_NOISE_MARKERS = [
    "Ranked by marks needed to reach the next grade point",
    "Compare with Friends",
    "Discover more",
]


def strip_trailing_noise_sections(text: str, markers: Optional[List[str]] = None) -> str:
    """
    Truncates text at the first occurrence of any marker in `markers`,
    keeping only what comes before it. If no marker is found, returns the
    text unchanged.
    """
    markers = markers if markers is not None else TRAILING_NOISE_MARKERS
    lowered = text.lower()
    cut_at = len(text)
    for marker in markers:
        idx = lowered.find(marker.lower())
        if idx != -1:
            cut_at = min(cut_at, idx)
    return text[:cut_at].strip()


def strip_repeated_boilerplate_sentences(text: str, repeat_threshold: int = 3, keep_copies: int = 1) -> str:
    """
    Some PDFs (especially exported from web pages, e.g. result-checker sites)
    embed hidden tooltip/accessibility text that repeats once per table row.
    This shows up as the exact same sentence appearing many times in a row
    in the extracted text — far more than any genuine sentence would repeat
    organically. Left in place, this noise can dominate retrieval since it
    gets embedded (and matched) far more often than any real, unique content.

    This detects sentences repeating more than `repeat_threshold` times
    across the document and trims them down to `keep_copies` occurrences,
    before the text is ever chunked or embedded.
    """
    # Split on sentence-ending punctuation followed by whitespace
    sentences = re.split(r"(?<=[.!?])\s+", text)

    def norm(s: str) -> str:
        return " ".join(s.split()).lower()

    counts: Dict[str, int] = {}
    for s in sentences:
        key = norm(s)
        if len(key) > 15:  # ignore very short fragments (e.g. table cell values)
            counts[key] = counts.get(key, 0) + 1

    seen: Dict[str, int] = {}
    kept_sentences = []
    for s in sentences:
        key = norm(s)
        if len(key) <= 15 or counts.get(key, 0) <= repeat_threshold:
            kept_sentences.append(s)
            continue
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= keep_copies:
            kept_sentences.append(s)
        # else: excess repeat of clearly-boilerplate text — drop it

    return " ".join(kept_sentences)


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[str]:
    """
    Split text into overlapping chunks by character count, breaking on
    paragraph/sentence boundaries where possible so chunks read cleanly.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)

        # Try to break on a paragraph or sentence boundary near the end,
        # rather than mid-word, unless we're at the very end of the text.
        if end < length:
            boundary = text.rfind("\n\n", start, end)
            if boundary == -1 or boundary <= start:
                boundary = text.rfind(". ", start, end)
            if boundary != -1 and boundary > start:
                end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def _word_set(text: str) -> Set[str]:
    """Extract a normalized bag of words (3+ chars) for similarity comparison."""
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def _jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def deduplicate_near_identical_chunks(
    pieces: List[str],
    similarity_threshold: float = 0.8,
    max_occurrences: int = 2,
) -> List[str]:
    """
    Many real-world documents (e.g. result sheets, boilerplate-heavy reports)
    repeat the same sentence dozens of times with only minor variation from
    chunk-boundary offsets. Left unfiltered, these near-duplicate chunks can
    dominate the vector store and starve retrieval of genuinely distinct
    content, since the repeated phrase gets embedded (and matched) far more
    often than any single unique passage.

    This uses word-overlap (Jaccard) similarity rather than exact string
    matching, since near-duplicates from a sliding chunking window rarely
    match byte-for-byte (different start/end offsets around the same text).
    Keeps at most `max_occurrences` copies of any near-identical passage.
    """
    groups: List[Dict] = []  # each: {"word_set": set, "count": int}
    kept: List[str] = []

    for piece in pieces:
        words = _word_set(piece)
        if not words:
            kept.append(piece)
            continue

        match = None
        for group in groups:
            if _jaccard_similarity(words, group["word_set"]) >= similarity_threshold:
                match = group
                break

        if match is None:
            groups.append({"word_set": words, "count": 1})
            kept.append(piece)
        elif match["count"] < max_occurrences:
            match["count"] += 1
            kept.append(piece)
        # else: this passage has already appeared `max_occurrences` times — skip it

    return kept


# --------------------------------------------------------------------------
# Vector store wrapper
# --------------------------------------------------------------------------

class VectorStore:
    """Thin wrapper around a ChromaDB collection with local embeddings."""

    def __init__(self, persist_dir: str = "./chroma_db", collection_name: str = "documents"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
        )

    def add_chunks(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
        self.collection.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {"source": c.source, "chunk_index": c.chunk_index, **c.metadata}
                for c in chunks
            ],
        )

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        per_source_cap: Optional[int] = None,
        ensure_source_coverage: bool = True,
    ) -> List[RetrievedChunk]:
        """
        Retrieve the most relevant chunks for a query, with three safeguards:

        1. Deduplication — many real-world PDFs (e.g. result sheets) repeat
           the same boilerplate sentence dozens of times. Without dedup,
           near-identical chunks can flood the top-N results and crowd out
           genuinely different content.
        2. Source diversification — no single document can supply more than
           `per_source_cap` chunks, so one document's repetitive text can't
           dominate every question's context.
        3. Guaranteed source coverage — for questions spanning many
           documents (e.g. "list marks for every semester"), a fixed small
           n_results budget shared across all sources means whichever
           document scores marginally lower on that specific wording can
           get silently dropped entirely, even though it's clearly
           relevant. To prevent that, this does a first pass guaranteeing
           the single best-matching chunk from *every* indexed source is
           included, then fills any remaining budget by best global match.
           This means multi-document questions reliably touch every
           document, even if the exact phrasing doesn't favor all of them
           equally in similarity terms.
        """
        if self.collection.count() == 0:
            return []

        all_sources = self.list_sources()
        num_sources = max(len(all_sources), 1)

        # If ensuring coverage, the effective budget must be at least large
        # enough to hold one chunk per source, even if the requested
        # n_results is smaller — otherwise coverage and the requested count
        # would directly conflict. The user's slider becomes a floor for
        # per-source top matches, not a hard ceiling that silently drops
        # entire documents from multi-document questions.
        effective_n_results = max(n_results, num_sources) if ensure_source_coverage else n_results

        # Default cap: enough per source to be useful, but not so much that
        # a handful of sources can crowd out coverage of the rest.
        if per_source_cap is None:
            per_source_cap = max(2, -(-effective_n_results // num_sources) + 1)  # ceil(n/num_sources)+1

        seen_word_sets: List[Set[str]] = []
        per_source_counts: Dict[str, int] = {}
        selected: List[RetrievedChunk] = []

        def try_add(doc: str, meta: Dict, dist: float) -> bool:
            words = _word_set(doc)
            if any(_jaccard_similarity(words, seen) >= 0.8 for seen in seen_word_sets):
                return False
            source = meta.get("source", "unknown")
            if per_source_counts.get(source, 0) >= per_source_cap:
                return False
            seen_word_sets.append(words)
            per_source_counts[source] = per_source_counts.get(source, 0) + 1
            selected.append(
                RetrievedChunk(
                    text=doc,
                    source=source,
                    chunk_index=meta.get("chunk_index", -1),
                    distance=dist,
                )
            )
            return True

        # Pass 1 — guarantee coverage: explicitly query each source on its
        # own (via a metadata filter), rather than hoping that source's
        # best chunk happens to land inside a shared global top-K pool.
        # This is the critical fix for multi-document consistency: with
        # several documents each contributing many chunks, a given
        # document's chunks can rank outside even a fairly large shared
        # pool for certain phrasings, silently dropping that document from
        # coverage on some questions but not others. Querying each source
        # directly removes that dependency entirely — every source's true
        # best match for this query is always found, every time.
        if ensure_source_coverage:
            for source in all_sources:
                try:
                    source_results = self.collection.query(
                        query_texts=[query_text],
                        n_results=1,
                        where={"source": source},
                    )
                except Exception:
                    continue
                s_docs = source_results.get("documents", [[]])[0]
                s_metas = source_results.get("metadatas", [[]])[0]
                s_dists = source_results.get("distances", [[]])[0]
                for doc, meta, dist in zip(s_docs, s_metas, s_dists):
                    try_add(doc, meta, dist)

        # Pass 2 — fill any remaining budget by best global match across an
        # over-fetched candidate pool, still respecting the per-source cap
        # and dedup from pass 1.
        pool_size = min(self.collection.count(), max(effective_n_results * 5, 40))
        results = self.collection.query(query_texts=[query_text], n_results=pool_size)
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            if len(selected) >= effective_n_results:
                break
            try_add(doc, meta, dist)

        return selected

    def list_sources(self) -> List[str]:
        if self.collection.count() == 0:
            return []
        data = self.collection.get()
        sources = sorted({m.get("source", "unknown") for m in data.get("metadatas", [])})
        return sources

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def clear(self) -> None:
        # Recreate the collection to wipe it out entirely
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name, embedding_function=self.embedding_fn
        )

    def count(self) -> int:
        return self.collection.count()


# --------------------------------------------------------------------------
# Ingestion pipeline
# --------------------------------------------------------------------------

def ingest_file(
    filepath: str,
    original_filename: str,
    store: VectorStore,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> int:
    """
    Load a file, chunk it, embed it, and add it to the vector store.

    Idempotent: any existing chunks previously stored under this exact
    filename are deleted first, so re-processing the same file (e.g. after
    a restart, or clicking "Process documents" again) always fully replaces
    its old chunks rather than stacking a duplicate copy on top of them.
    Duplicate stacking was a real bug here previously — it silently doubled
    up chunks for re-processed files, which skewed retrieval in confusing,
    hard-to-diagnose ways (the per-source cap filled up with duplicate
    content, crowding out genuinely distinct chunks from that same file).

    Returns the number of chunks added.
    """
    store.delete_source(original_filename)

    raw_text = load_document(filepath)
    raw_text = strip_trailing_noise_sections(raw_text)
    raw_text = strip_repeated_boilerplate_sentences(raw_text)
    pieces = chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    pieces = deduplicate_near_identical_chunks(pieces)

    # Stable id based on filename + position + content prefix. Since
    # delete_source() above already clears prior chunks for this filename,
    # this no longer needs a random suffix to dodge collisions — a stable
    # id is actually preferable, since chunks with the same id will just
    # cleanly overwrite in chromadb if this file is ever re-added without
    # going through delete_source for any reason.
    chunks = []
    for i, piece in enumerate(pieces):
        digest = hashlib.sha1(f"{original_filename}-{i}-{piece[:50]}".encode()).hexdigest()[:16]
        chunks.append(
            Chunk(
                id=digest,
                text=piece,
                source=original_filename,
                chunk_index=i,
            )
        )

    store.add_chunks(chunks)
    return len(chunks)


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a helpful assistant answering questions using ONLY the provided document excerpts.

Rules:
- Base your answer strictly on the provided context. Do not use outside knowledge.
- If the context doesn't contain enough information to answer, say so clearly instead of guessing.
- When you use information from a source, cite it inline like [source_filename].
- Be concise and direct. Don't pad your answer with unnecessary preamble.
- When asked to list or tabulate items (e.g. marks for every semester), include
  every matching row from every source in the context. Never abbreviate the
  list, sample it, or say the rest follow the same pattern.
"""


def fit_chunks_to_context_budget(
    chunks: List[RetrievedChunk],
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> List[RetrievedChunk]:
    """
    Drop the lowest-value chunks until the context fits the per-request token
    budget, taking one chunk per source in round-robin order so a document
    never loses its representation entirely to a chunk-heavy neighbour. Without
    this, a question spanning many documents builds a context so large that
    Groq rejects the request outright, or leaves no room for the answer, which
    then arrives truncated mid-table.
    """
    by_source: Dict[str, List[RetrievedChunk]] = {}
    for c in chunks:
        by_source.setdefault(c.source, []).append(c)

    order: List[RetrievedChunk] = []
    while any(by_source.values()):
        for source_chunks in by_source.values():
            if source_chunks:
                order.append(source_chunks.pop(0))

    kept: Set[int] = set()
    used = 0
    for c in order:
        cost = _estimate_tokens(c.text) + 16  # + the [Source: ...] header line
        if used + cost > max_tokens and kept:
            break
        used += cost
        kept.add(id(c))

    return [c for c in chunks if id(c) in kept]


def trim_chat_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Keep only the most recent turns, each shortened, to protect the budget."""
    trimmed = []
    for m in history[-MAX_HISTORY_MESSAGES:]:
        content = m["content"]
        if len(content) > MAX_HISTORY_CHARS:
            content = content[:MAX_HISTORY_CHARS] + " ..."
        trimmed.append({"role": m["role"], "content": content})
    return trimmed


def build_context_block(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(f"[Source: {c.source}, chunk {c.chunk_index}]\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(
    question: str,
    retrieved_chunks: List[RetrievedChunk],
    api_key: str,
    model: str = "openai/gpt-oss-120b",
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Call the Groq API (free tier) to produce a grounded answer.
    Groq is OpenAI-API-compatible, so we use the `openai` client with a
    custom base_url rather than a Groq-specific SDK.
    """
    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)

    context_block = build_context_block(fit_chunks_to_context_budget(retrieved_chunks))

    user_content = f"""Context from uploaded documents:

{context_block}

Question: {question}"""

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(trim_chat_history(chat_history or []))
    messages.append({"role": "user", "content": user_content})

    response = client.chat.completions.create(
        model=model,
        max_tokens=_answer_token_budget(
            "".join(m["content"] for m in messages)
        ),
        messages=messages,
    )

    choice = response.choices[0]
    answer = choice.message.content or ""
    if choice.finish_reason == "length":
        answer += (
            "\n\n_⚠️ This answer hit the model's output limit and is cut off. "
            "Ask about fewer documents at a time (e.g. one semester per question)._"
        )
    return answer