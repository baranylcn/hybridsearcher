import pytest

pytest.importorskip("numpy")

from conftest import FakeEmbedder

from hybridsearcher.errors import HybridSearcherError, IndexMismatchError
from hybridsearcher.searcher import HybridSearcher


def ids(results):
    return [result.id for result in results]


VECTOR_DOCS = [
    {"id": "A", "text": "apple pie", "vector": [1, 0]},
    {"id": "B", "text": "banana split", "vector": [0, 1]},
    {"id": "C", "text": "apple", "vector": [0.05, 1]},
]


@pytest.fixture
def vector_searcher():
    with HybridSearcher() as searcher:
        searcher.add_documents(VECTOR_DOCS)
        yield searcher


def test_document_found_by_both_retrievers_ranks_first(vector_searcher):
    assert set(ids(vector_searcher.search("apple", query_vector=[0, 1], mode="lexical"))) == {
        "A",
        "C",
    }
    assert ids(vector_searcher.search("apple", query_vector=[0, 1], mode="dense"))[:2] == [
        "B",
        "C",
    ]
    hybrid = vector_searcher.search("apple", query_vector=[0, 1], mode="hybrid")
    assert ids(hybrid)[0] == "C"
    assert set(ids(hybrid)) == {"A", "B", "C"}


def test_dense_mode_returns_cosine_scores(vector_searcher):
    results = vector_searcher.search("anything", query_vector=[1, 0], mode="dense")
    assert ids(results)[0] == "A"
    assert results[0].score == pytest.approx(1.0)
    assert results[-1].score == pytest.approx(0.0)


def test_default_mode_is_hybrid_when_a_query_vector_is_available(vector_searcher):
    results = vector_searcher.search("apple", query_vector=[0, 1], explain=True)
    assert ids(results)[0] == "C"
    assert results[0].explain is not None
    assert results[0].explain.lexical_rank is not None
    assert results[0].explain.dense_rank is not None


def test_default_mode_is_lexical_without_a_way_to_embed_the_query(vector_searcher):
    results = vector_searcher.search("apple", explain=True)
    assert set(ids(results)) == {"A", "C"}
    assert all(result.explain and result.explain.dense_rank is None for result in results)


def test_explain_reports_each_retrievers_rank_and_score(vector_searcher):
    results = vector_searcher.search("banana", query_vector=[0, 1], explain=True)
    top = results[0]
    assert top.id == "B"
    assert top.explain is not None
    assert (top.explain.lexical_rank, top.explain.dense_rank) == (1, 1)
    assert top.explain.lexical_score > 0
    assert top.explain.dense_score == pytest.approx(1.0)
    only_dense = next(r for r in results if r.id == "A")
    assert only_dense.explain is not None
    assert only_dense.explain.lexical_rank is None
    assert only_dense.explain.lexical_score is None
    assert only_dense.explain.dense_rank is not None


def test_explain_is_off_by_default(vector_searcher):
    assert vector_searcher.search("apple")[0].explain is None


def test_embedder_embeds_documents_and_queries(embedder):
    with HybridSearcher(embedder=embedder) as searcher:
        searcher.add_documents(
            [
                {"id": "db", "text": "vector databases store embeddings"},
                {"id": "food", "text": "cooking pasta with tomato sauce"},
            ]
        )
        assert embedder.document_calls == 2
        results = searcher.search("embeddings in a vector store", explain=True)
        assert ids(results)[0] == "db"
        assert embedder.query_calls == 1
        assert results[0].explain is not None
        assert results[0].explain.dense_rank == 1


def test_documents_with_vectors_are_not_embedded(embedder):
    with HybridSearcher(embedder=embedder) as searcher:
        searcher.add_documents(
            [
                {"id": "own", "text": "has its own vector", "vector": [1.0] * 256},
                {"id": "auto", "text": "needs embedding"},
            ]
        )
        assert embedder.document_calls == 1


def test_documents_without_vectors_stay_lexical_only():
    with HybridSearcher() as searcher:
        searcher.add_documents(
            [
                {"id": "with", "text": "shared words", "vector": [1, 0]},
                {"id": "without", "text": "shared words"},
            ]
        )
        assert ids(searcher.search("shared", query_vector=[1, 0], mode="dense")) == ["with"]
        assert set(ids(searcher.search("shared", query_vector=[1, 0], mode="hybrid"))) == {
            "with",
            "without",
        }


def test_index_without_vectors_cannot_do_dense_search_without_a_query_vector():
    with HybridSearcher() as searcher:
        searcher.add_documents([{"id": "a", "text": "plain text"}])
        with pytest.raises(HybridSearcherError, match="query vector"):
            searcher.search("plain", mode="dense")
        assert searcher.search("plain", query_vector=[1, 0], mode="dense") == []


def test_update_text_re_embeds(embedder):
    with HybridSearcher(embedder=embedder) as searcher:
        searcher.add_documents([{"id": "a", "text": "cats purr softly"}])
        assert ids(searcher.search("cats purr", mode="dense")) == ["a"]
        searcher.update("a", text="rockets reach orbit")
        assert embedder.document_calls == 2
        results = searcher.search("rockets orbit", mode="dense")
        assert results[0].score > 0.8
        stale = searcher.search("cats purr", mode="dense")
        assert stale[0].score < 0.1


def test_update_without_text_change_keeps_the_vector(embedder):
    with HybridSearcher(embedder=embedder) as searcher:
        searcher.add_documents([{"id": "a", "text": "cats purr"}])
        searcher.update("a", metadata={"v": 2})
        assert embedder.document_calls == 1


def test_update_can_replace_the_vector(vector_searcher):
    before = vector_searcher.search("zzz", query_vector=[0, 1], mode="dense")
    assert next(r for r in before if r.id == "A").score == pytest.approx(0.0)
    vector_searcher.update("A", vector=[0, 1])
    after = vector_searcher.search("zzz", query_vector=[0, 1], mode="dense")
    assert next(r for r in after if r.id == "A").score == pytest.approx(1.0)


def test_changing_text_of_a_document_with_its_own_vector_needs_a_new_vector(vector_searcher):
    with pytest.raises(HybridSearcherError, match=r"vector="):
        vector_searcher.update("A", text="completely different")
    assert vector_searcher.get("A").text == "apple pie"
    vector_searcher.update("A", text="completely different", vector=[1, 0])
    assert vector_searcher.get("A").text == "completely different"


def test_delete_removes_documents_from_dense_results(vector_searcher):
    assert ids(vector_searcher.search("x", query_vector=[1, 0], mode="dense"))[0] == "A"
    vector_searcher.delete("A")
    assert "A" not in ids(vector_searcher.search("x", query_vector=[1, 0], mode="dense"))


def test_documents_added_after_the_index_is_loaded_are_searchable(vector_searcher):
    vector_searcher.search("x", query_vector=[1, 0], mode="dense")
    vector_searcher.add_documents([{"id": "D", "text": "later", "vector": [1, 0.01]}])
    assert ids(vector_searcher.search("x", query_vector=[1, 0], mode="dense"))[:2] == ["A", "D"]


def test_filter_applies_to_dense_search():
    with HybridSearcher() as searcher:
        searcher.add_documents(
            [
                {"id": "a", "text": "t", "vector": [1, 0], "metadata": {"kind": "x"}},
                {"id": "b", "text": "t", "vector": [1, 0.1], "metadata": {"kind": "y"}},
            ]
        )
        results = searcher.search("t", query_vector=[1, 0], mode="dense", filter={"kind": "y"})
        assert ids(results) == ["b"]
        hybrid = searcher.search("t", query_vector=[1, 0], filter={"kind": "y"})
        assert ids(hybrid) == ["b"]


def test_vector_dimension_must_match_the_index(vector_searcher):
    with pytest.raises(ValueError, match="dimension"):
        vector_searcher.add_documents([{"id": "bad", "text": "x", "vector": [1, 2, 3]}])
    assert "bad" not in vector_searcher
    assert len(vector_searcher) == 3
    with pytest.raises(ValueError, match="share a dimension"):
        vector_searcher.add_documents(
            [{"id": "p", "text": "x", "vector": [1, 2]}, {"id": "q", "text": "y", "vector": [1]}]
        )


def test_invalid_mode_and_rrf_k(vector_searcher):
    with pytest.raises(ValueError, match="mode"):
        vector_searcher.search("apple", mode="semantic")
    with pytest.raises(ValueError, match="rrf_k"):
        HybridSearcher(rrf_k=0)


def test_vectors_and_settings_persist_across_sessions(tmp_path):
    path = tmp_path / "idx.db"
    with HybridSearcher(path, embedder=FakeEmbedder()) as first:
        first.add_documents(
            [
                {"id": "db", "text": "vector databases store embeddings"},
                {"id": "food", "text": "cooking pasta with tomato sauce"},
            ]
        )
    again = FakeEmbedder()
    with HybridSearcher(path, embedder=again) as second:
        assert ids(second.search("embeddings", mode="dense"))[0] == "db"
        assert again.document_calls == 0


def test_reopening_without_a_custom_embedder_explains_what_is_missing(tmp_path):
    path = tmp_path / "idx.db"
    with HybridSearcher(path, embedder=FakeEmbedder()) as first:
        first.add_documents([{"id": "db", "text": "vector databases"}])
    with HybridSearcher(path) as second:
        assert ids(second.search("vector")) == ["db"]
        with pytest.raises(HybridSearcherError, match=r"fake/bow-256"):
            second.search("vector", mode="dense")
        assert ids(second.search("x", mode="dense", query_vector=[1.0] * 256)) == ["db"]


def test_opening_an_index_with_a_different_embedder_is_refused(tmp_path):
    path = tmp_path / "idx.db"
    with HybridSearcher(path, embedder=FakeEmbedder("model-a")) as first:
        first.add_documents([{"id": "a", "text": "hello"}])
    with pytest.raises(IndexMismatchError, match="model-a"):
        HybridSearcher(path, embedder=FakeEmbedder("model-b"))


def test_an_empty_index_can_switch_embedders(tmp_path):
    path = tmp_path / "idx.db"
    HybridSearcher(path, embedder=FakeEmbedder("model-a")).close()
    with HybridSearcher(path, embedder=FakeEmbedder("model-b")) as searcher:
        searcher.add_documents([{"id": "a", "text": "hello"}])


def test_hybrid_weights_shift_the_ranking_toward_one_retriever(vector_searcher):
    search = vector_searcher.search
    assert ids(search("apple", query_vector=[0, 1], mode="hybrid"))[0] == "C"
    assert ids(search("apple", query_vector=[0, 1], weights={"lexical": 0}))[0] == "B"
    assert ids(search("apple", query_vector=[0, 1], weights={"dense": 0}))[:2] == ["C", "A"]
    assert ids(search("apple", query_vector=[0, 1], weights={"lexical": 0.01}))[0] == "B"


@pytest.mark.parametrize(
    "weights",
    [{"bm25": 1}, {"lexical": -1}, {"dense": float("nan")}, {"lexical": 0, "dense": 0}],
)
def test_invalid_weights_are_rejected(vector_searcher, weights):
    with pytest.raises(ValueError, match="weight"):
        vector_searcher.search("apple", query_vector=[0, 1], weights=weights)


def test_evaluate_passes_weights_to_hybrid(embedder):
    texts = ["red apple pie", "green apple tart", "banana split", "cherry cake", "apple apple"]
    with HybridSearcher(embedder=embedder) as searcher:
        searcher.add_documents([{"id": str(i), "text": t} for i, t in enumerate(texts)])
        judgments = {"banana dessert": ["2"], "pie with fruit": ["0"], "cake": ["3"]}
        dense = searcher.evaluate(judgments, k=3, modes=["dense"])
        dense_only = searcher.evaluate(judgments, k=3, modes=["hybrid"], weights={"lexical": 0})
        assert dense_only.scores["hybrid"] == dense.scores["dense"]
        with pytest.raises(ValueError, match="weights"):
            searcher.evaluate(judgments, weights={"bm25": 1})
