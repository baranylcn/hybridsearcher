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
