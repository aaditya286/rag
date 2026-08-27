"""
Groq judge for DeepEval metrics.

Lets you use Groq's FREE models as the evaluation judge instead of OpenAI.
Groq exposes an OpenAI-compatible endpoint, and deepeval ships a `LocalModel`
that speaks that protocol *and* implements deepeval's schema-based generation
(which the metrics require), so we build the judge on top of it rather than
hand-rolling an OpenAI client wrapper.

Usage:
    from groq_judge import get_groq_judge
    from deepeval.metrics import AnswerRelevancyMetric

    judge = get_groq_judge()          # reads GROQ_API_KEY from the environment
    metric = AnswerRelevancyMetric(model=judge)
"""

import os

from deepeval.models import LocalModel

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Lighter model for judging; on Groq's free tier the token-per-minute limit is
# per model, so judging here draws from a separate bucket than a 120b generator.
DEFAULT_JUDGE_MODEL = "openai/gpt-oss-20b"


def get_groq_judge(
    api_key: str | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    base_url: str = GROQ_BASE_URL,
) -> LocalModel:
    """
    Return a deepeval judge backed by a free Groq model.

    Args:
        api_key: Groq API key. Defaults to the GROQ_API_KEY environment variable.
        model:   Groq model id to judge with (see check_groq_models.py).
        base_url: Groq's OpenAI-compatible base URL.
    """
    api_key = api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set — cannot build a Groq judge.")

    return LocalModel(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
    )
