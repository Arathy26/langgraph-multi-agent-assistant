import json
from types import SimpleNamespace

import pytest

from src import docs_index


def test_load_passages_splits_paragraphs(tmp_path):
    (tmp_path / "a.txt").write_text("First paragraph.\n\nSecond   paragraph\nwraps.", encoding="utf-8")
    passages = docs_index.load_passages(tmp_path)
    assert [p.text for p in passages] == ["First paragraph.", "Second paragraph wraps."]
    assert passages[0].source == "a.txt"


def test_load_passages_needs_documents(tmp_path):
    with pytest.raises(ValueError):
        docs_index.load_passages(tmp_path)


def test_search_orders_by_similarity():
    passages = [docs_index.Passage("a", "x"), docs_index.Passage("b", "y")]
    index = docs_index.DocIndex(passages, [[1, 0], [0, 1]], lambda q: [0.1, 0.9])
    assert index.search("q", k=1)[0][0].source == "b"
    with pytest.raises(ValueError):
        index.search("  ")


class FakeEmbeddings:
    def __init__(self):
        self.calls = 0

    def create(self, model, input):
        self.calls += 1
        data = [SimpleNamespace(index=i, embedding=[float(len(text)), 1.0]) for i, text in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)))  # out of order on purpose


def test_build_index_caches_embeddings(tmp_path):
    (tmp_path / "a.txt").write_text("one\n\ntwo two", encoding="utf-8")
    cache = tmp_path / "cache.json"
    client = SimpleNamespace(embeddings=FakeEmbeddings())
    first = docs_index.build_index(client, tmp_path, cache, "m")
    assert first.vectors == [[3.0, 1.0], [7.0, 1.0]]  # order restored
    assert client.embeddings.calls == 1
    docs_index.build_index(client, tmp_path, cache, "m")
    assert client.embeddings.calls == 1  # second build used the cache
    (tmp_path / "a.txt").write_text("one\n\nchanged", encoding="utf-8")
    docs_index.build_index(client, tmp_path, cache, "m")
    assert client.embeddings.calls == 2  # a changed document rebuilds it


def test_corrupt_cache_is_rebuilt(tmp_path):
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")
    cache = tmp_path / "cache.json"
    cache.write_text("not json", encoding="utf-8")
    client = SimpleNamespace(embeddings=FakeEmbeddings())
    docs_index.build_index(client, tmp_path, cache, "m")
    assert json.loads(cache.read_text())["vectors"] == [[3.0, 1.0]]
