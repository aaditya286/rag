"""
pytest configuration shared across the whole project.

Ensures the project root (where rag_engine.py lives) is importable no matter
how pytest is invoked (`pytest`, `python -m pytest`, from any CWD), and keeps
sentence-transformers from spawning noisy tokenizer threads during tests.
"""

import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
