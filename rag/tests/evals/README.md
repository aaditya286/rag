# DeepEval Evaluation Setup for RAG Application

## What's Set Up

- **DeepEval integration** — end-to-end eval suite for the RAG pipeline.
- **Free judge by default** — uses a Groq model (`openai/gpt-oss-120b`) as the
  evaluation judge via deepeval's `LocalModel`, so **no OpenAI key is required**.
  If `OPENAI_API_KEY` is set, it uses OpenAI's `gpt-4o-mini` instead (more stable).
- **RAG metrics** — Answer Relevancy, Faithfulness (quick), plus Contextual
  Relevancy / Precision / Recall (full).
- **Test dataset** — 10 reference-free goldens (`.dataset.json`) covering typical
  multi-document questions. The quick metrics don't need `expected_output`.
- **Eval suite** — `tests/evals/test_rag_app.py`.

## Setup Before Running Evals

### 1. Set your API key

```bash
cp .env.example .env
# Edit .env and set at least:
#   GROQ_API_KEY=gsk_...          (required — used for generation AND judging)
#   GROQ_MODEL=openai/gpt-oss-120b  (optional generation model override)
#   OPENAI_API_KEY=...            (optional — only to judge with gpt-4o-mini)
```

Get a free Groq key at https://console.groq.com. An OpenAI key is optional.

Run `python check_groq_models.py` to confirm which Groq models are currently
available (Groq rotates them periodically).

### 2. Index some documents

The eval suite tests the pipeline against whatever is in `./chroma_db`, so index
documents first:

```bash
streamlit run app.py
# Upload one or more documents and click "Process documents".
```

### 3. Run the evaluation suite

```bash
# A single golden (recommended on the free tier — see note below)
python -m pytest tests/evals/test_rag_app.py -k golden0 -v

# The full suite
python -m pytest tests/evals/test_rag_app.py -v
```

## Free-tier rate limits (important)

Groq's free tier is capped **per model** at roughly **8,000 tokens/minute**. To
stay under it, the suite:

- **Generates** answers with `openai/gpt-oss-20b` and **judges** with
  `openai/gpt-oss-120b` — two different models, so generation and judging draw
  from separate token buckets.
- Retrieves a small context (`n_results=3`, no forced per-source coverage) and
  caps answers at 512 tokens.

Even so, running all 10 goldens back-to-back can exhaust the per-minute budget.
If you hit `RateLimitError` / 429, run a few goldens at a time (`-k golden0`,
`-k golden1`, …) with a short pause between, or set `OPENAI_API_KEY` to judge
with OpenAI and avoid the Groq judge bucket entirely.

## Metrics

- **Answer Relevancy** — is the answer relevant to the question?
- **Faithfulness** — is the answer grounded in the retrieved context?
- **Contextual Relevancy** — is the retrieved context relevant to the question?
- **Contextual Precision / Recall** — did retrieval find the right chunks?
  (these need `expected_output`, so they're not in the default quick set)

## Files

- `test_rag_app.py` — the eval suite (parametrized over the dataset).
- `metrics.py` — metric sets and judge selection (Groq by default, OpenAI if keyed).
- `groq_judge.py` — helper that builds a free Groq judge (`LocalModel`).
- `.dataset.json` — 10 reference-free goldens.

## Troubleshooting

**"No documents indexed in vector store"** — run the app and process documents first.

**`RateLimitError` / 429** — free-tier token cap; see the rate-limit note above.

**"Evaluation LLM outputted an invalid JSON"** — the judge model struggled to
produce strict JSON. Keep the judge on `openai/gpt-oss-120b` (the 20b model is
less reliable here), or set `OPENAI_API_KEY` to judge with `gpt-4o-mini`.

**"model_decommissioned" / 404** — the model was retired. Run
`python check_groq_models.py` and update `GROQ_MODEL` / the judge model.
