"""Semantic search over the company documents (embeddings, cosine similarity, a small JSON cache)."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src import config


@dataclass(frozen=True)
class Passage:
    source: str
    text: str


def load_passages(docs_dir: Path) -> list[Passage]:
    """Every paragraph of every .txt file in the folder."""
    passages = []
    for path in sorted(Path(docs_dir).glob("*.txt")):
        for block in path.read_text(encoding="utf-8").split("\n\n"):
            text = " ".join(block.split())
            if text:
                passages.append(Passage(path.name, text))
    if not passages:
        raise ValueError(f"No .txt documents found in {docs_dir}")
    return passages


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def embed_texts(client, texts: list[str], model: str, batch_size: int = 100) -> list[list[float]]:
    """Embed texts in batches; keeps the input order."""
    if any(not text.strip() for text in texts):
        raise ValueError("cannot embed an empty text")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        response = client.embeddings.create(model=model, input=texts[start : start + batch_size])
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
    return vectors


class DocIndex:
    def __init__(self, passages: list[Passage], vectors: list[list[float]], embed_query: Callable[[str], list[float]]):
        if len(passages) != len(vectors):
            raise ValueError("one vector per passage is required")
        self.passages = passages
        self.vectors = vectors
        self.embed_query = embed_query

    def search(self, query: str, k: int = 4) -> list[tuple[Passage, float]]:
        """The k passages closest in meaning to the query, best first."""
        if not query.strip():
            raise ValueError("the query is empty")
        vector = self.embed_query(query)
        scored = [(passage, cosine(vector, other)) for passage, other in zip(self.passages, self.vectors)]
        return sorted(scored, key=lambda item: item[1], reverse=True)[:k]


def _digest(passages: list[Passage], model: str) -> str:
    text = model + "\n" + "\n".join(f"{p.source}|{p.text}" for p in passages)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_index(client, docs_dir: Path = config.DOCS_DIR, cache_path: Path = config.INDEX_CACHE,
                model: str = config.OPENAI_EMBEDDING_MODEL) -> DocIndex:
    """Load the documents and their embeddings. Embeddings are cached until a document changes."""
    passages = load_passages(docs_dir)
    digest = _digest(passages, model)
    vectors = None
    cache_path = Path(cache_path)
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("digest") == digest:
                vectors = cached["vectors"]
        except (json.JSONDecodeError, KeyError):
            vectors = None
    if vectors is None:
        vectors = embed_texts(client, [p.text for p in passages], model)
        cache_path.write_text(json.dumps({"digest": digest, "vectors": vectors}), encoding="utf-8")
    return DocIndex(passages, vectors, lambda query: embed_texts(client, [query], model)[0])
