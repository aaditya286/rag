"""
Check what Groq models are currently available.

Run with:
    python check_groq_models.py

Reads GROQ_API_KEY from your environment or a local .env file.
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

# Load GROQ_API_KEY from a .env file if present (without this, running the
# script standalone would never see a key stored only in .env).
load_dotenv()

api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    print("GROQ_API_KEY not set (put it in .env or export it).")
    raise SystemExit(1)

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
)

try:
    models = client.models.list()
    print("Available Groq models:")
    for model in sorted(models.data, key=lambda m: m.id):
        # context_window is a Groq-specific field; guard with getattr so the
        # script still works if the API stops returning it.
        ctx = getattr(model, "context_window", None)
        ctx_str = f" (context: {ctx})" if ctx else ""
        print(f"  - {model.id}{ctx_str}")
except Exception as e:
    print(f"Error fetching models: {e}")
