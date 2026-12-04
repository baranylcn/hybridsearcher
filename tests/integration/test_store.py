import sqlite3
import struct

import pytest

from hybridsearcher.analysis import get_analyzer
from hybridsearcher.errors import DuplicateDocumentError, IndexMismatchError
from hybridsearcher.filters import compile_filter
from hybridsearcher.store import Store


def put(store, doc_id, text, language="en", metadata=None):
    terms = get_analyzer(language).terms(text)
    return store.insert(doc_id, text, language, metadata or {}, terms)


@pytest.fixture
def store():
    with_store = Store()
    yield with_store
    with_store.close()


def test_insert_and_get_roundtrip(store):
    rowid = put(store, "a", "Hello world", metadata={"year": 2024, "tags": ["x"]})
    doc = store.get("a")
    assert doc is not None
    assert (doc.rowid, doc.id, doc.text, doc.language) == (rowid, "a", "Hello world", "en")
    assert doc.metadata == {"year": 2024, "tags": ["x"]}
    assert store.get("missing") is None


def test_metadata_keeps_non_ascii_text(store):
    put(store, "a", "x", metadata={"city": "İstanbul"})
    assert store.get("a").metadata == {"city": "İstanbul"}


def test_count_languages_and_fetch(store):
    ids = [put(store, "a", "one"), put(store, "b", "iki", "tr"), put(store, "c", "drei", "de")]
    assert store.count() == 3
    assert store.languages() == ["de", "en", "tr"]
    fetched = store.fetch([ids[0], ids[2], 9999])
    assert sorted(doc.id for doc in fetched.values()) == ["a", "c"]


def test_duplicate_id_is_rejected(store):
    put(store, "a", "one")
    with pytest.raises(DuplicateDocumentError):
        put(store, "a", "two")


def test_failed_transaction_rolls_back_the_whole_batch(store):
    def add_batch():
        with store.transaction():
            put(store, "a", "one")
            put(store, "a", "again")

    with pytest.raises(DuplicateDocumentError):
        add_batch()
    assert store.count() == 0


def test_update_replaces_fields_and_terms(store):
    rowid = put(store, "a", "cats purr")
    store.update(rowid, "dogs bark", "en", {"v": 2}, get_analyzer("en").terms("dogs bark"))
    assert store.get("a").text == "dogs bark"
    assert store.get("a").metadata == {"v": 2}
    assert store.fts_search('"cat"', 10) == []
    assert [r for r, _ in store.fts_search('"dog"', 10)] == [rowid]


def test_delete_removes_documents_terms_and_vectors(store):
    a, b = put(store, "a", "alpha beta"), put(store, "b", "alpha gamma")
    store.put_vectors([a, b], [b"1234", b"5678"])
    assert store.delete(["a", "nope"]) == [a]
    assert store.count() == 1
    assert [r for r, _ in store.fts_search('"alpha"', 10)] == [b]
    assert store.vector_count() == 1
    assert store.delete([]) == []


def test_fts_search_ranks_by_bm25_and_scores_are_positive(store):
    weak = put(store, "weak", "python is a language used for many things")
    strong = put(store, "strong", "python python python")
    hits = store.fts_search('"python"', 10)
    assert [rowid for rowid, _ in hits] == [strong, weak]
    assert all(score > 0 for _, score in hits)
    assert hits[0][1] > hits[1][1]


def test_fts_search_respects_limit_and_filter(store):
    for i in range(5):
        put(store, f"d{i}", "shared term", metadata={"n": i})
    assert len(store.fts_search('"share"', 3)) == 3
    condition, params = compile_filter({"n": {"gte": 3}})
    hits = store.fts_search('"share"', 10, condition, params)
    assert {store.fetch([r])[r].id for r, _ in hits} == {"d3", "d4"}


def test_filter_rowids(store):
    a = put(store, "a", "x", metadata={"k": 1})
    put(store, "b", "x", metadata={"k": 2})
    condition, params = compile_filter({"k": 1})
    assert store.filter_rowids(condition, params) == [a]


def test_vectors_roundtrip_and_stream_in_batches(store):
    ids = [put(store, f"d{i}", "t") for i in range(5)]
    blobs = [struct.pack("<f", float(i)) for i in range(5)]
    store.put_vectors(ids, blobs)
    assert store.vector_count() == 5
    assert store.get_vectors([ids[1], ids[3]]) == {ids[1]: blobs[1], ids[3]: blobs[3]}
    batches = list(store.iter_vectors(batch_size=2))
    assert [len(rowids) for rowids, _ in batches] == [2, 2, 1]
    assert [rowid for rowids, _ in batches for rowid in rowids] == ids
    store.put_vectors([ids[0]], [b"\x00\x00\x00\x00"])
    assert store.vector_count() == 5
    store.delete_vectors([ids[0], ids[1]])
    assert store.vector_count() == 3


def test_meta_roundtrip(store):
    assert store.get_meta("language") is None
    store.set_meta("language", "tr")
    store.set_meta("language", "de")
    assert store.get_meta("language") == "de"


def test_data_survives_reopening(tmp_path):
    path = tmp_path / "nested" / "index.db"
    first = Store(path)
    with first.transaction():
        put(first, "a", "persistent text")
        first.set_meta("k", "v")
    first.close()
    second = Store(path)
    doc = second.get("a")
    assert doc is not None
    assert doc.text == "persistent text"
    assert second.get_meta("k") == "v"
    assert [r for r, _ in second.fts_search('"persist"', 5)]
    second.close()


def test_foreign_sqlite_file_is_rejected(tmp_path):
    path = tmp_path / "other.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE unrelated (x)")
    conn.commit()
    conn.close()
    with pytest.raises(IndexMismatchError, match="not a hybridsearcher index"):
        Store(path)


def test_unknown_schema_version_is_rejected(tmp_path):
    path = tmp_path / "future.db"
    first = Store(path)
    first.set_meta("schema_version", "99")
    first._conn.commit()
    first.close()
    with pytest.raises(IndexMismatchError, match="schema version"):
        Store(path)


def test_document_count_stays_correct_through_inserts_deletes_and_rollbacks(store):
    with store.transaction():
        put(store, "a", "one")
        put(store, "b", "two")
    assert store.count() == 2
    with store.transaction():
        store.delete(["a"])
    assert store.count() == 1

    def failing_batch():
        with store.transaction():
            put(store, "c", "three")
            put(store, "b", "duplicate")

    with pytest.raises(DuplicateDocumentError):
        failing_batch()
    assert store.count() == 1


def test_languages_follow_inserts_updates_deletes_and_rollbacks(store):
    assert store.languages() == []
    with store.transaction():
        a = put(store, "a", "one")
        put(store, "b", "iki", "tr")
    assert store.languages() == ["en", "tr"]
    with store.transaction():
        store.update(a, "uno", "es", {}, get_analyzer("es").terms("uno"))
    assert store.languages() == ["es", "tr"]
    with store.transaction():
        store.delete(["b"])
    assert store.languages() == ["es"]

    def failing_batch():
        with store.transaction():
            put(store, "c", "drei", "de")
            put(store, "a", "duplicate")

    with pytest.raises(DuplicateDocumentError):
        failing_batch()
    assert store.languages() == ["es"]
