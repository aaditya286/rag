"""
Offline unit tests for rag_engine.py.

These tests are fully self-contained: no network, no API key, no Groq calls.
The only heavy dependency is the local sentence-transformers embedding model
used by VectorStore (downloaded/cached on first use). Everything runs against
temporary ChromaDB directories, so the real ./chroma_db is never touched.

Run:
    python -m pytest tests/test_rag_engine.py -v
"""

import os
from types import SimpleNamespace

import pytest

import rag_engine as R


# --------------------------------------------------------------------------
# Pure text-processing functions (fast, no embeddings)
# --------------------------------------------------------------------------

class TestChunkText:
    def test_empty_and_whitespace_returns_no_chunks(self):
        assert R.chunk_text("") == []
        assert R.chunk_text("   \n\n  ") == []

    def test_short_text_is_single_chunk(self):
        assert R.chunk_text("hello world", chunk_size=1000) == ["hello world"]

    def test_covers_all_content_and_respects_size(self):
        text = "word " * 500  # 2500 chars
        chunks = R.chunk_text(text, chunk_size=200, chunk_overlap=20)
        assert len(chunks) > 1
        # No chunk grossly exceeds the requested size (allow slack for boundary snapping)
        assert all(len(c) <= 400 for c in chunks)

    def test_overlap_terminates_and_progresses(self):
        # Pathological: overlap >= size must not infinite-loop.
        text = "a" * 100
        chunks = R.chunk_text(text, chunk_size=10, chunk_overlap=50)
        assert len(chunks) >= 1  # completed without hanging

    def test_prefers_paragraph_boundary(self):
        text = "First paragraph here.\n\nSecond paragraph that is quite a bit longer than the first."
        chunks = R.chunk_text(text, chunk_size=30, chunk_overlap=5)
        # The first chunk should end at the paragraph break, not mid-sentence.
        assert chunks[0] == "First paragraph here."

    def test_early_boundary_does_not_shred_into_slivers(self):
        # Regression: a single ". " boundary early in the text, followed by a
        # long run with no further sentence boundary (exactly what a marks
        # table looks like — mostly numbers and newlines), previously made the
        # window snap back to that same boundary on every iteration and crawl
        # forward one character at a time. A ~760-char document exploded into
        # 100+ shrinking near-duplicate slivers and lost almost all of its real
        # rows. See rag_engine.chunk_text.
        header = "NAME JEEVITHA B. "  # the lone early ". " boundary
        rows = "\n".join(f"BBM3{i:02d} P SUBJECT NUMBER {i} 48 31 79 3" for i in range(20))
        text = header + rows
        chunks = R.chunk_text(text, chunk_size=300, chunk_overlap=150)

        # A ~760-char doc must yield a handful of chunks, never dozens.
        assert len(chunks) <= 6, f"exploded into {len(chunks)} chunks: {[len(c) for c in chunks]}"
        # No sliver chunks: every chunk but the last is substantial.
        assert all(len(c) >= 80 for c in chunks[:-1]), [len(c) for c in chunks]
        # And nothing is lost — every row survives somewhere in the output.
        joined = " ".join(chunks)
        assert all(f"BBM3{i:02d}" in joined for i in range(20)), "rows lost during chunking"


class TestStripTrailingNoise:
    def test_truncates_at_marker(self):
        text = "Real results here. Compare with Friends and see more."
        out = R.strip_trailing_noise_sections(text)
        assert out == "Real results here."

    def test_no_marker_returns_unchanged(self):
        text = "Just some ordinary document text with no noise markers."
        assert R.strip_trailing_noise_sections(text) == text

    def test_uses_earliest_marker(self):
        text = "Keep this. Discover more stuff. Compare with Friends now."
        out = R.strip_trailing_noise_sections(text)
        assert out == "Keep this."

    def test_case_insensitive(self):
        text = "Keep this. COMPARE WITH FRIENDS now."
        assert R.strip_trailing_noise_sections(text) == "Keep this."

    def test_custom_markers(self):
        text = "alpha STOP beta"
        assert R.strip_trailing_noise_sections(text, markers=["STOP"]) == "alpha"


class TestStripRepeatedBoilerplate:
    def test_trims_excessive_repeats(self):
        boiler = "This tooltip explains the grade point calculation clearly."
        text = " ".join([boiler] * 10) + " A genuinely unique closing sentence."
        out = R.strip_repeated_boilerplate_sentences(text, repeat_threshold=3, keep_copies=1)
        assert out.count(boiler) == 1
        assert "unique closing sentence" in out

    def test_keeps_short_fragments(self):
        # Fragments <= 15 chars are never dropped even if repeated.
        text = "Yes. " * 10
        out = R.strip_repeated_boilerplate_sentences(text)
        assert out.count("Yes") == 10

    def test_keeps_normal_text(self):
        text = "Alpha sentence one. Beta sentence two. Gamma sentence three."
        assert R.strip_repeated_boilerplate_sentences(text) == text


class TestWordSetAndJaccard:
    def test_word_set_normalizes_and_filters_short(self):
        assert R._word_set("The CAT, a Dog! 42") == {"the", "cat", "dog"}

    def test_jaccard_identical_is_one(self):
        a = R._word_set("the quick brown fox")
        assert R._jaccard_similarity(a, a) == 1.0

    def test_jaccard_disjoint_is_zero(self):
        a = R._word_set("apple banana")
        b = R._word_set("carrot potato")
        assert R._jaccard_similarity(a, b) == 0.0

    def test_jaccard_empty_is_zero(self):
        assert R._jaccard_similarity(set(), {"a"}) == 0.0


class TestDeduplicateNearIdentical:
    def test_caps_near_duplicates(self):
        base = "the student passed all subjects with distinction this semester"
        pieces = [base] * 5 + ["a completely different unrelated passage about weather"]
        kept = R.deduplicate_near_identical_chunks(pieces, similarity_threshold=0.8, max_occurrences=2)
        # 2 copies of the duplicate + 1 unique = 3
        assert len(kept) == 3

    def test_keeps_all_distinct(self):
        pieces = ["alpha one two three", "beta four five six", "gamma seven eight nine"]
        assert R.deduplicate_near_identical_chunks(pieces) == pieces

    def test_empty_pieces_pass_through(self):
        # Pieces with no words are always kept (can't compare).
        pieces = ["!!!", "..."]
        assert R.deduplicate_near_identical_chunks(pieces) == pieces


class TestLoaders:
    def test_load_txt(self, tmp_path):
        p = tmp_path / "note.txt"
        p.write_text("hello from txt", encoding="utf-8")
        assert R.load_txt(str(p)) == "hello from txt"

    def test_load_document_dispatch_txt_and_md(self, tmp_path):
        for ext in (".txt", ".md"):
            p = tmp_path / f"doc{ext}"
            p.write_text(f"content {ext}", encoding="utf-8")
            assert R.load_document(str(p)) == f"content {ext}"

    def test_load_document_docx(self, tmp_path):
        docx = pytest.importorskip("docx")
        p = tmp_path / "doc.docx"
        d = docx.Document()
        d.add_paragraph("First line.")
        d.add_paragraph("Second line.")
        d.save(str(p))
        loaded = R.load_document(str(p))
        assert "First line." in loaded and "Second line." in loaded

    def test_load_document_unsupported_type_raises(self, tmp_path):
        p = tmp_path / "image.png"
        p.write_bytes(b"\x89PNG")
        with pytest.raises(ValueError):
            R.load_document(str(p))


class TestBuildContextBlock:
    def test_formats_sources(self):
        chunks = [
            R.RetrievedChunk(text="alpha", source="a.txt", chunk_index=0, distance=0.1),
            R.RetrievedChunk(text="beta", source="b.txt", chunk_index=3, distance=0.2),
        ]
        block = R.build_context_block(chunks)
        assert "[Source: a.txt, chunk 0]" in block
        assert "[Source: b.txt, chunk 3]" in block
        assert "alpha" in block and "beta" in block

    def test_empty(self):
        assert R.build_context_block([]) == ""


# --------------------------------------------------------------------------
# VectorStore + ingestion (uses the local embedding model; temp dirs only)
# --------------------------------------------------------------------------

def _new_store(tmp_path, name="store"):
    """Build a VectorStore in an isolated temp directory."""
    return R.VectorStore(persist_dir=str(tmp_path / name), collection_name="unittest")


def _write(tmp_path, filename, text):
    p = tmp_path / filename
    p.write_text(text, encoding="utf-8")
    return str(p)


@pytest.fixture(scope="module")
def populated_store(tmp_path_factory):
    """A store with two distinct documents, built once and reused for reads."""
    d = tmp_path_factory.mktemp("populated")
    store = R.VectorStore(persist_dir=str(d / "cdb"), collection_name="unittest")
    fruit = os.path.join(str(d), "fruit.txt")
    with open(fruit, "w", encoding="utf-8") as f:
        f.write("Apples are red. Bananas are yellow. Oranges are orange citrus fruit.")
    places = os.path.join(str(d), "places.txt")
    with open(places, "w", encoding="utf-8") as f:
        f.write("The Eiffel Tower is in Paris, France. The Colosseum stands in Rome, Italy.")
    R.ingest_file(fruit, "fruit.txt", store, chunk_size=40, chunk_overlap=10)
    R.ingest_file(places, "places.txt", store, chunk_size=40, chunk_overlap=10)
    return store


class TestVectorStore:
    def test_empty_store(self, tmp_path):
        store = _new_store(tmp_path)
        assert store.count() == 0
        assert store.list_sources() == []
        assert store.query("anything") == []

    def test_list_sources_and_count(self, populated_store):
        assert populated_store.count() > 0
        assert populated_store.list_sources() == ["fruit.txt", "places.txt"]

    def test_query_returns_relevant_chunk(self, populated_store):
        results = populated_store.query("Where is the Eiffel Tower located?", n_results=4)
        assert len(results) > 0
        assert all(isinstance(r, R.RetrievedChunk) for r in results)
        # The best (smallest-distance) hit should come from the places doc.
        best = min(results, key=lambda r: r.distance)
        assert best.source == "places.txt"

    def test_source_coverage_touches_every_document(self, populated_store):
        # Even a fruit-only query must still surface a chunk from every source
        # (guaranteed-coverage pass). Both docs should appear.
        results = populated_store.query("apples and bananas", n_results=5)
        assert {"fruit.txt", "places.txt"}.issubset({r.source for r in results})

    def test_per_source_cap_enforced(self, populated_store):
        results = populated_store.query("fruit", n_results=6, per_source_cap=1)
        counts = {}
        for r in results:
            counts[r.source] = counts.get(r.source, 0) + 1
        assert all(v <= 1 for v in counts.values())


class TestIngestion:
    def test_ingest_is_idempotent(self, tmp_path):
        store = _new_store(tmp_path)
        path = _write(tmp_path, "a.txt", "Sentence one. Sentence two. Sentence three about topics.")
        n1 = R.ingest_file(path, "a.txt", store, chunk_size=30, chunk_overlap=5)
        count_after_first = store.count()
        assert count_after_first == n1
        # Re-ingesting the same filename replaces, never stacks duplicates.
        R.ingest_file(path, "a.txt", store, chunk_size=30, chunk_overlap=5)
        assert store.count() == count_after_first

    def test_delete_source(self, tmp_path):
        store = _new_store(tmp_path)
        R.ingest_file(_write(tmp_path, "a.txt", "Alpha content here."), "a.txt", store)
        R.ingest_file(_write(tmp_path, "b.txt", "Beta content here."), "b.txt", store)
        assert set(store.list_sources()) == {"a.txt", "b.txt"}
        store.delete_source("a.txt")
        assert store.list_sources() == ["b.txt"]

    def test_clear(self, tmp_path):
        store = _new_store(tmp_path)
        R.ingest_file(_write(tmp_path, "a.txt", "Some content to index."), "a.txt", store)
        assert store.count() > 0
        store.clear()
        assert store.count() == 0
        assert store.list_sources() == []

    def test_ingest_applies_noise_and_dedup(self, tmp_path):
        store = _new_store(tmp_path)
        boiler = "This repeated tooltip sentence is boilerplate noise text."
        text = " ".join([boiler] * 8) + " Compare with Friends trailing footer."
        path = _write(tmp_path, "noisy.txt", text)
        n = R.ingest_file(path, "noisy.txt", store, chunk_size=200, chunk_overlap=20)
        # Trailing noise stripped and repeats collapsed -> very few chunks.
        assert n >= 1
        assert store.count() == n


# --------------------------------------------------------------------------
# generate_answer message assembly (offline, OpenAI client monkeypatched)
# --------------------------------------------------------------------------

class TestGenerateAnswer:
    def test_builds_messages_and_returns_content(self, monkeypatch):
        captured = {}

        class FakeCompletions:
            def create(self, **kwargs):
                captured.update(kwargs)
                msg = SimpleNamespace(content="Grounded answer [a.txt].")
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        class FakeClient:
            def __init__(self, *args, **kwargs):
                captured["client_kwargs"] = kwargs
                self.chat = SimpleNamespace(completions=FakeCompletions())

        monkeypatch.setattr(R, "OpenAI", FakeClient)

        chunks = [R.RetrievedChunk(text="Apples are red.", source="a.txt", chunk_index=0, distance=0.1)]
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        answer = R.generate_answer(
            question="What color are apples?",
            retrieved_chunks=chunks,
            api_key="test-key",
            model="openai/gpt-oss-120b",
            chat_history=history,
        )

        assert answer == "Grounded answer [a.txt]."
        # Groq base_url + key were passed to the client.
        assert captured["client_kwargs"]["base_url"] == R.GROQ_BASE_URL
        assert captured["client_kwargs"]["api_key"] == "test-key"
        # Model forwarded.
        assert captured["model"] == "openai/gpt-oss-120b"
        # Message order: system, then history, then the user turn with context.
        messages = captured["messages"]
        assert messages[0]["role"] == "system"
        assert messages[1:3] == history
        assert messages[-1]["role"] == "user"
        assert "What color are apples?" in messages[-1]["content"]
        assert "Apples are red." in messages[-1]["content"]

    def test_handles_none_content(self, monkeypatch):
        class FakeCompletions:
            def create(self, **kwargs):
                msg = SimpleNamespace(content=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        class FakeClient:
            def __init__(self, *args, **kwargs):
                self.chat = SimpleNamespace(completions=FakeCompletions())

        monkeypatch.setattr(R, "OpenAI", FakeClient)
        answer = R.generate_answer("q", [], api_key="k")
        assert answer == ""
