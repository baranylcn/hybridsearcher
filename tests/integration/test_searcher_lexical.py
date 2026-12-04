import pytest

from hybridsearcher.errors import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    UnsupportedLanguageError,
)
from hybridsearcher.searcher import HybridSearcher
from hybridsearcher.types import Document


@pytest.fixture
def searcher():
    with HybridSearcher() as instance:
        yield instance


def ids(results):
    return [result.id for result in results]


def stored(searcher, doc_id):
    document = searcher.get(doc_id)
    assert document is not None
    return document


def test_add_and_search(searcher):
    added = searcher.add_documents(
        [
            {"id": "1", "text": "Qdrant is a vector database."},
            {"id": "2", "text": "BM25 is a lexical retrieval algorithm."},
        ]
    )
    assert added == 2
    assert len(searcher) == 2
    results = searcher.search("lexical retrieval")
    assert ids(results) == ["2"]
    assert results[0].text == "BM25 is a lexical retrieval algorithm."
    assert results[0].score > 0
    assert results[0].explain is None


def test_accepts_document_objects_and_metadata(searcher):
    searcher.add_documents([Document("a", "hello world", {"year": 2024})])
    assert searcher.search("hello")[0].metadata == {"year": 2024}


def test_empty_batch_and_empty_query(searcher):
    assert searcher.add_documents([]) == 0
    searcher.add_documents([{"id": "a", "text": "something"}])
    assert searcher.search("") == []
    assert searcher.search("!!!") == []


def test_top_k_limits_results_and_must_be_positive(searcher):
    searcher.add_documents([{"id": str(i), "text": "common word"} for i in range(8)])
    assert len(searcher.search("common", top_k=3)) == 3
    with pytest.raises(ValueError, match="top_k"):
        searcher.search("common", top_k=0)


def test_duplicate_ids_reject_the_whole_batch(searcher):
    searcher.add_documents([{"id": "a", "text": "first"}])
    with pytest.raises(DuplicateDocumentError):
        searcher.add_documents([{"id": "b", "text": "new"}, {"id": "a", "text": "again"}])
    assert len(searcher) == 1
    assert "b" not in searcher


def test_get_and_contains(searcher):
    searcher.add_documents([{"id": "a", "text": "hello", "metadata": {"k": 1}, "language": "tr"}])
    assert searcher.get("a") == Document("a", "hello", {"k": 1}, "tr")
    assert searcher.get("missing") is None
    assert "a" in searcher
    assert "missing" not in searcher
    assert 5 not in searcher


def test_update_changes_what_is_found(searcher):
    searcher.add_documents([{"id": "a", "text": "cats purr", "metadata": {"v": 1}}])
    searcher.update("a", text="dogs bark")
    assert searcher.search("cats") == []
    assert ids(searcher.search("dogs")) == ["a"]
    assert stored(searcher, "a").metadata == {"v": 1}
    searcher.update("a", metadata={"v": 2})
    assert stored(searcher, "a").text == "dogs bark"
    assert stored(searcher, "a").metadata == {"v": 2}


def test_update_unknown_document(searcher):
    with pytest.raises(DocumentNotFoundError):
        searcher.update("nope", text="x")


def test_delete(searcher):
    searcher.add_documents([{"id": "a", "text": "alpha"}, {"id": "b", "text": "alpha beta"}])
    assert searcher.delete("a") == 1
    assert searcher.delete(["b", "zzz"]) == 1
    assert len(searcher) == 0
    assert searcher.search("alpha") == []


def test_filter_restricts_results(searcher):
    searcher.add_documents(
        [
            {"id": "old", "text": "release notes", "metadata": {"year": 2019}},
            {"id": "new", "text": "release notes", "metadata": {"year": 2024}},
        ]
    )
    assert ids(searcher.search("release", filter={"year": {"gte": 2022}})) == ["new"]


def test_mixed_language_index_finds_each_document_in_its_own_language(searcher):
    searcher.add_documents(
        [
            {"id": "tr", "text": "Öğrencilerin kitapları masada duruyor", "language": "tr"},
            {"id": "en", "text": "The students are reading their books", "language": "en"},
            {"id": "zh", "text": "东京大学是日本的一所大学", "language": "zh"},
        ]
    )
    assert ids(searcher.search("öğrenci kitap")) == ["tr"]
    assert ids(searcher.search("student book")) == ["en"]
    assert ids(searcher.search("东京大学")) == ["zh"]


def test_turkish_documents_match_queries_without_turkish_letters(searcher):
    searcher.add_documents([{"id": "a", "text": "İstanbul'da çalışıyorum", "language": "tr"}])
    assert ids(searcher.search("calisiyorum", language="tr")) == ["a"]
    assert ids(searcher.search("ISTANBUL")) == ["a"]


def test_unknown_language_is_rejected_before_anything_is_written(searcher):
    with pytest.raises(UnsupportedLanguageError):
        searcher.add_documents(
            [{"id": "a", "text": "fine"}, {"id": "b", "text": "oops", "language": "klingon"}]
        )
    assert len(searcher) == 0


def test_default_language_is_remembered_across_sessions(tmp_path):
    path = tmp_path / "idx.db"
    with HybridSearcher(path, language="tr") as first:
        first.add_documents([{"id": "a", "text": "kitapları"}])
    with HybridSearcher(path) as second:
        assert stored(second, "a").language == "tr"
        second.add_documents([{"id": "b", "text": "kitaplar"}])
        assert stored(second, "b").language == "tr"
        assert sorted(ids(second.search("kitap"))) == ["a", "b"]


def test_documents_survive_reopening(tmp_path):
    path = tmp_path / "idx.db"
    with HybridSearcher(path) as first:
        first.add_documents([{"id": "a", "text": "persistent search"}])
    with HybridSearcher(path) as second:
        assert len(second) == 1
        assert ids(second.search("persistent")) == ["a"]


@pytest.mark.parametrize(("language", "expected"), [("en", 1), ("generic", 20), ("th", 20)])
def test_pruning_spares_languages_indexed_as_syllables_or_bigrams(monkeypatch, language, expected):
    monkeypatch.setattr("hybridsearcher.lexical.PRUNE_MIN_DOCS", 10)
    texts = ["aaa bbb" if i == 19 else f"aaa filler{i}" for i in range(20)]
    with HybridSearcher(language=language) as instance:
        instance.add_documents([{"id": f"d{i}", "text": text} for i, text in enumerate(texts)])
        assert len(instance.search("aaa bbb", mode="lexical", top_k=50)) == expected
