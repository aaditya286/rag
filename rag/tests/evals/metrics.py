"""
Metrics for evaluating the RAG application.
These metrics focus on both retrieval quality and answer generation quality.

Evaluation judge:
  - If OPENAI_API_KEY is set, uses OpenAI's gpt-4o-mini (very stable judge).
  - Otherwise, falls back to a FREE Groq model via deepeval's LocalModel
    (Groq exposes an OpenAI-compatible endpoint), so the eval suite runs with
    no OpenAI key and no cost — only GROQ_API_KEY is required.
"""

import os

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Groq model used as the judge when no OpenAI key is available.
# gpt-oss-120b reliably emits the strict JSON deepeval's metrics require (the
# smaller 20b model frequently produces malformed JSON and fails judging).
# The eval suite generates ANSWERS with a different model (gpt-oss-20b) so that
# generation and judging draw from separate free-tier TPM buckets — Groq's
# token-per-minute limit is scoped per model. Run check_groq_models.py if this
# model is ever decommissioned.
GROQ_JUDGE_MODEL = "openai/gpt-oss-120b"


def get_evaluation_model():
    """
    Return a judge model for deepeval metrics.

    Returns either the string "gpt-4o-mini" (when OPENAI_API_KEY is set, which
    deepeval routes to OpenAI natively) or a configured LocalModel instance
    pointed at Groq's free OpenAI-compatible endpoint.
    """
    if os.environ.get("OPENAI_API_KEY"):
        # deepeval treats a bare string as an OpenAI model name.
        return "gpt-4o-mini"

    groq_key = os.environ.get("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError(
            "No evaluation judge available: set OPENAI_API_KEY (for gpt-4o-mini) "
            "or GROQ_API_KEY (to use a free Groq model as the judge)."
        )

    # LocalModel speaks the OpenAI-compatible protocol and implements
    # deepeval's schema-based generation, so it works as a drop-in judge
    # against Groq. (deepeval must be installed to import this.)
    from deepeval.models import LocalModel

    return LocalModel(
        model=os.environ.get("GROQ_JUDGE_MODEL", GROQ_JUDGE_MODEL),
        api_key=groq_key,
        base_url=GROQ_BASE_URL,
        temperature=0,
    )


# RAG-specific metrics for evaluating the complete pipeline
def get_rag_metrics():
    """Get full RAG metrics (note: precision/recall need expected_output)."""
    model = get_evaluation_model()
    return [
        # Retrieval metrics
        ContextualRelevancyMetric(threshold=0.5, model=model),
        ContextualPrecisionMetric(threshold=0.5, model=model),
        ContextualRecallMetric(threshold=0.5, model=model),

        # Generation metrics
        AnswerRelevancyMetric(threshold=0.5, model=model),
        FaithfulnessMetric(threshold=0.5, model=model),
    ]


# Simplified metrics for quick iteration.
# These only need input / actual_output / retrieval_context (no expected_output).
def get_rag_quick_metrics():
    """Get simplified RAG metrics."""
    model = get_evaluation_model()
    return [
        AnswerRelevancyMetric(threshold=0.5, model=model),
        FaithfulnessMetric(threshold=0.5, model=model),
    ]


# Retrieval-only metrics for debugging retrieval issues
def get_retrieval_metrics():
    """Get retrieval-only metrics."""
    model = get_evaluation_model()
    return [
        ContextualRelevancyMetric(threshold=0.5, model=model),
        ContextualPrecisionMetric(threshold=0.5, model=model),
    ]
