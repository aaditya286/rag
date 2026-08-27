"""
Eval suite for the RAG application using DeepEval.
This uses the no-tracing template since the user opted for tracing later.

SETUP INSTRUCTIONS:
1. Set GROQ_API_KEY environment variable (get free key at https://console.groq.com)
2. Run the Streamlit app: streamlit run app.py
3. Upload documents and click "Process documents"
4. Then run: python -m pytest tests/evals/test_rag_app.py -v
"""

import os
import pytest
from dotenv import load_dotenv

from deepeval import assert_test
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import LLMTestCase

from rag_engine import VectorStore, generate_answer

# Load environment variables for Groq API key
load_dotenv()

# Initialize the vector store (same as in app.py)
store = VectorStore(persist_dir="./chroma_db")


def run_rag_app(question: str) -> tuple:
    """
    Run the RAG application and return the actual output and retrieval context.
    This mimics the app.py behavior for evaluation purposes.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set. Set it in .env file or environment.")
    
    # Retrieve relevant chunks. Keep this small and skip guaranteed per-source
    # coverage during evaluation: we're scoring answer quality per question, and
    # a large multi-document context quickly exhausts Groq's free-tier
    # token-per-minute budget once the judge also starts making calls.
    retrieved_chunks = store.query(question, n_results=3, ensure_source_coverage=False)
    
    # Generate answer - try multiple models if one fails.
    # We prefer gpt-oss-20b for GENERATION so it uses a different free-tier TPM
    # bucket than the 120b judge (see metrics.py). An explicit GROQ_MODEL env
    # var still wins if set. Only currently-available Groq models are listed
    # (run check_groq_models.py to refresh).
    models_to_try = [
        os.environ.get("GROQ_MODEL"),
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
    ]
    
    actual_output = None
    last_error = None
    
    for model in models_to_try:
        if not model:
            continue
        try:
            actual_output = generate_answer(
                question=question,
                retrieved_chunks=retrieved_chunks,
                api_key=api_key,
                model=model,
                max_tokens=512,
            )
            break  # Success! Use this model
        except Exception as e:
            last_error = e
            print(f"Model {model} failed: {e}")
            continue
    
    if actual_output is None:
        raise ValueError(f"All models failed. Last error: {last_error}")
    
    # Extract retrieval context for metrics
    retrieval_context = [chunk.text for chunk in retrieved_chunks]
    
    return actual_output, retrieval_context


# Load the dataset
dataset = EvaluationDataset()
dataset.add_goldens_from_json_file(file_path="tests/evals/.dataset.json")


@pytest.mark.parametrize("golden", dataset.goldens)
def test_rag_app(golden: Golden):
    """
    Test the RAG application with each golden from the dataset.
    Evaluates both retrieval quality and answer generation quality.
    
    SETUP REQUIRED:
    1. Set GROQ_API_KEY environment variable (get free key at https://console.groq.com)
    2. Run streamlit run app.py, upload documents, and click "Process documents"
    """
    # Skip test if no documents are indexed
    if store.count() == 0:
        pytest.skip(
            "No documents indexed in vector store. "
            "Please run 'streamlit run app.py', upload documents, and click 'Process documents' first."
        )
    
    # Skip test if no Groq API key
    if not os.environ.get("GROQ_API_KEY"):
        pytest.skip(
            "GROQ_API_KEY not set. Please set it in .env file or as environment variable. "
            "Get a free key at https://console.groq.com"
        )
    
    # Import metrics here to avoid initialization errors during collection
    from metrics import get_rag_quick_metrics
    
    # Run the RAG application
    actual_output, retrieval_context = run_rag_app(golden.input)
    
    # Create test case with retrieval context
    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        expected_output=getattr(golden, "expected_output", None),
        retrieval_context=retrieval_context if retrieval_context else None,
    )
    
    # Assert test with RAG metrics
    assert_test(
        test_case=test_case,
        metrics=get_rag_quick_metrics(),
    )
