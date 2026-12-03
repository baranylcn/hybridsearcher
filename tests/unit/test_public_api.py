import hybridsearcher


def test_every_exported_name_exists():
    for name in hybridsearcher.__all__:
        assert hasattr(hybridsearcher, name), name


def test_version_is_a_release_string():
    assert hybridsearcher.__version__.count(".") == 2


def test_errors_share_one_base_class():
    for name in hybridsearcher.__all__:
        if name.endswith("Error") and name != "HybridSearcherError":
            assert issubclass(getattr(hybridsearcher, name), hybridsearcher.HybridSearcherError)


def test_top_level_quickstart():
    with hybridsearcher.HybridSearcher() as searcher:
        searcher.add_documents([{"id": "1", "text": "BM25 is a lexical retrieval algorithm."}])
        assert searcher.search("lexical retrieval")[0].id == "1"
