from hybridsearcher import lexical
from hybridsearcher.analysis import get_analyzer
from hybridsearcher.lexical import build_match, search
from hybridsearcher.store import Store


def test_build_match_quotes_and_deduplicates():
    assert build_match(["run", "fast", "run"]) == '"run" OR "fast"'


def test_build_match_neutralizes_fts_syntax():
    assert build_match(['a"b']) == '"a""b"'
    assert build_match(["and", "not", "near"]) == '"and" OR "not" OR "near"'


def test_build_match_without_terms_is_none():
    assert build_match([]) is None


def test_search_with_no_terms_returns_nothing():
    store = Store()
    assert search(store, [], 10) == []
    store.close()


def test_search_finds_documents_through_the_analyzer():
    store = Store()
    analyzer = get_analyzer("en")
    rowid = store.insert("a", "Dogs running", "en", {}, analyzer.terms("Dogs running"))
    hits = search(store, analyzer.terms("a dog runs"), 5)
    assert [r for r, _ in hits] == [rowid]
    store.close()


def build_store(monkeypatch, docs):
    monkeypatch.setattr(lexical, "PRUNE_MIN_DOCS", 10)
    store = Store()
    analyzer = get_analyzer("en")
    with store.transaction():
        for i, text in enumerate(docs):
            store.insert(f"d{i}", text, "en", {}, analyzer.terms(text))
    return store


COMMON_DOCS = [f"common filler {i}" for i in range(19)] + ["common special"]


def test_frequent_terms_are_pruned_on_large_indexes(monkeypatch):
    store = build_store(monkeypatch, COMMON_DOCS)
    assert lexical.prune_frequent_terms(store, ["common", "special"]) == ["special"]
    hits = search(store, ["common", "special"], 50)
    assert [store.fetch([r])[r].id for r, _ in hits] == ["d19"]


def test_kept_terms_survive_pruning(monkeypatch):
    store = build_store(monkeypatch, COMMON_DOCS)
    assert lexical.prune_frequent_terms(store, ["common", "special"], keep={"common"}) == [
        "common",
        "special",
    ]
    hits = search(store, ["common", "special"], 50, keep={"common"})
    assert len(hits) == 20


def test_rarest_term_is_kept_when_every_term_is_frequent(monkeypatch):
    store = build_store(monkeypatch, [f"alpha beta {i % 2}" for i in range(20)])
    assert lexical.prune_frequent_terms(store, ["alpha", "beta"]) == ["alpha"]


def test_single_term_queries_are_never_pruned(monkeypatch):
    store = build_store(monkeypatch, COMMON_DOCS)
    assert lexical.prune_frequent_terms(store, ["common"]) == ["common"]
    assert len(search(store, ["common"], 50)) == 20


def test_small_indexes_are_not_pruned(monkeypatch):
    store = build_store(monkeypatch, COMMON_DOCS[:5])
    monkeypatch.setattr(lexical, "PRUNE_MIN_DOCS", 10_000)
    assert lexical.prune_frequent_terms(store, ["common", "special"]) == ["common", "special"]


def test_document_frequencies_are_cached_and_refreshed_after_growth(monkeypatch):
    store = build_store(monkeypatch, COMMON_DOCS)
    assert store.document_frequencies(["common", "special", "absent"]) == {
        "common": 20,
        "special": 1,
        "absent": 0,
    }
    analyzer = get_analyzer("en")
    store.insert("late", "special", "en", {}, analyzer.terms("special"))
    assert store.document_frequencies(["special"]) == {"special": 1}
    with store.transaction():
        for i in range(10):
            store.insert(f"more{i}", "special", "en", {}, analyzer.terms("special"))
    assert store.document_frequencies(["special"]) == {"special": 12}
