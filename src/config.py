"""Settings read from the .env file in the project folder."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DOCS_DIR = ROOT / "data" / "docs"
INDEX_CACHE = ROOT / "data" / "index_cache.json"
EVAL_QUESTIONS = ROOT / "data" / "eval_questions.json"
EVAL_RESULTS = ROOT / "data" / "eval_results.json"
EVAL_RESULTS_PARTIAL = ROOT / "data" / "eval_results_partial.json"


def _get(name: str, default: str) -> str:
    value = os.getenv(name, "").strip().strip('"').strip("'")
    return value or default


OPENAI_CHAT_MODEL = _get("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = _get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


def openai_api_key() -> str:
    key = _get("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing. Copy .env.example to .env and add your key.")
    return key
