from __future__ import annotations

import numpy as np

from app.retrieval.embeddings import load_or_build_vectors, make_embedder, normalize, vectors_path
from app.retrieval.index import Retriever

DOC = "05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf"
TEXTS = [
    "Algo providers must be empanelled with the exchange before offering strategies.",
    "Access is given only through a unique client specific API key and a whitelisted static IP.",
    "Brokers shall run pre trade risk checks on quantity, price band and order value.",
]
CONCEPTS = ["registration approval vendor", "credential address login", "risk limits checks"]


class ConceptEmbedder:
    name = "concept-test"

    def __init__(self):
        self.passage_calls = 0

    def _vector(self, text: str) -> list[float]:
        words = set(text.lower().split())
        return [len(words & set(c.split())) + 0.01 for c in CONCEPTS]

    def passages(self, texts):
        self.passage_calls += 1
        return normalize([self._vector(CONCEPTS[i % 3]) for i, _ in enumerate(texts)])

    def queries(self, texts):
        return normalize([self._vector(t) for t in texts])


def corpus():
    chunks = [{"id": f"05-p{i + 1}-c1", "document": DOC, "page": i + 1, "text": t} for i, t in enumerate(TEXTS)]
    return {"pages": {DOC: {str(i + 1): t for i, t in enumerate(TEXTS)}}, "chunks": chunks, "registry": {}}


def test_dense_ranking_finds_paraphrase_that_keywords_miss():
    plain = Retriever(corpus())
    assert plain.search(["shared login credential"], k=1) == []
    embedder = ConceptEmbedder()
    hybrid = Retriever(corpus(), embedder=embedder, vectors=embedder.passages(TEXTS))
    assert hybrid.hybrid
    assert hybrid.search(["shared login credential"], k=1)[0].page == 2


def test_hybrid_keeps_keyword_matches_on_top():
    embedder = ConceptEmbedder()
    hybrid = Retriever(corpus(), embedder=embedder, vectors=embedder.passages(TEXTS))
    assert hybrid.search(["empanelled exchange algo providers", "risk limits checks"], k=3)[0].page == 1


def test_vectors_cached_and_rebuilt_when_model_changes(tmp_path):
    index = tmp_path / "index.json"
    embedder = ConceptEmbedder()
    first = load_or_build_vectors(embedder, TEXTS, index)
    second = load_or_build_vectors(embedder, TEXTS, index)
    assert embedder.passage_calls == 1 and np.allclose(first, second) and vectors_path(index).exists()
    embedder.name = "other-model"
    load_or_build_vectors(embedder, TEXTS, index)
    assert embedder.passage_calls == 2


def test_embedding_model_none_disables_hybrid(make_settings):
    assert make_embedder(make_settings(embedding_model="none")) is None
    assert make_embedder(make_settings()) is None
