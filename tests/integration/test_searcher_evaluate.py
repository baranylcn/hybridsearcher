import pytest

from hybridsearcher.searcher import HybridSearcher

DOCS = [
    {"id": "db", "text": "vector databases store embeddings for similarity search"},
    {"id": "bm25", "text": "bm25 ranks documents by term frequency and rarity"},
    {"id": "pasta", "text": "cooking pasta with tomato sauce and basil"},
    {"id": "tr", "text": "öğrenciler kütüphanede kitap okuyor", "language": "tr"},
]
JUDGMENTS = {
    "embeddings similarity": ["db"],
    "term frequency ranking": ["bm25"],
    "tomato pasta": {"pasta": 2},
    "kitap okumak": ["tr"],
}


def test_lexical_only_index_is_scored_in_lexical_mode():
    with HybridSearcher() as searcher:
        searcher.add_documents(DOCS)
        report = searcher.evaluate(JUDGMENTS)
    assert list(report.scores) == ["lexical"]
    assert report.queries == 4
    assert report.scores["lexical"].recall == pytest.approx(1.0)
    assert report.scores["lexical"].mrr == pytest.approx(1.0)


def test_embedder_adds_dense_and_hybrid_modes():
    pytest.importorskip("numpy")
    from conftest import FakeEmbedder

    with HybridSearcher(embedder=FakeEmbedder()) as searcher:
        searcher.add_documents(DOCS)
        report = searcher.evaluate(JUDGMENTS, k=3)
    assert list(report.scores) == ["lexical", "dense", "hybrid"]
    assert report.k == 3
    assert report.scores["hybrid"].recall == pytest.approx(1.0)
    assert "hybrid" in str(report)


def test_modes_can_be_chosen():
    with HybridSearcher() as searcher:
        searcher.add_documents(DOCS)
        report = searcher.evaluate(JUDGMENTS, modes=["lexical"])
    assert list(report.scores) == ["lexical"]


def test_unanswerable_query_scores_zero():
    with HybridSearcher() as searcher:
        searcher.add_documents(DOCS)
        report = searcher.evaluate({"zzzz qqqq": ["db"]})
    assert report.scores["lexical"].recall == 0.0
    assert report.scores["lexical"].mrr == 0.0
