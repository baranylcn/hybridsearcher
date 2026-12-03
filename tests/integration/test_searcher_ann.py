import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("usearch")

from hybridsearcher.searcher import HybridSearcher  # noqa: E402
from hybridsearcher.vectors import AnnIndex, ExactIndex  # noqa: E402

DIM = 16


def make_docs(count, start=0, seed=3):
    rng = np.random.default_rng(seed + start)
    vectors = rng.standard_normal((count, DIM))
    return [
        {
            "id": f"d{start + i}",
            "text": f"document number {start + i}",
            "vector": vectors[i].tolist(),
            "metadata": {"parity": (start + i) % 2},
        }
        for i in range(count)
    ]


def nearest(searcher, doc, **kwargs):
    """Ids of the closest documents. HNSW is approximate and its parallel build is not
    deterministic, so tests ask for the top few instead of exactly one."""
    results = searcher.search("x", query_vector=doc["vector"], mode="dense", top_k=5, **kwargs)
    return [result.id for result in results]


def test_ann_index_finds_documents_by_vector():
    docs = make_docs(300)
    with HybridSearcher(vector_index="ann") as searcher:
        searcher.add_documents(docs)
        assert "d17" in nearest(searcher, docs[17])
        assert isinstance(searcher._dense, AnnIndex)
        hybrid = searcher.search("document number 5", query_vector=docs[5]["vector"], top_k=3)
        assert hybrid[0].id == "d5"


def test_filters_work_with_ann():
    docs = make_docs(300)
    with HybridSearcher(vector_index="ann") as searcher:
        searcher.add_documents(docs)
        odd = searcher.search("x", query_vector=docs[10]["vector"], mode="dense", top_k=5)
        assert len(odd) == 5
        results = searcher.search(
            "x", query_vector=docs[10]["vector"], mode="dense", top_k=5, filter={"parity": 1}
        )
        assert len(results) == 5
        assert all(result.metadata["parity"] == 1 for result in results)
        narrow = searcher.search(
            "x", query_vector=docs[10]["vector"], mode="dense", filter={"parity": 0, "n": 1}
        )
        assert narrow == []


def test_updates_and_deletes_are_reflected():
    docs = make_docs(100)
    with HybridSearcher(vector_index="ann") as searcher:
        searcher.add_documents(docs)
        assert "d4" in nearest(searcher, docs[4])
        searcher.delete("d4")
        assert "d4" not in nearest(searcher, docs[4])
        searcher.update("d9", vector=docs[4]["vector"])
        assert "d9" in nearest(searcher, docs[4])


def test_graph_is_saved_on_close_and_reused(tmp_path, monkeypatch):
    path = tmp_path / "idx.db"
    docs = make_docs(200)
    with HybridSearcher(path, vector_index="ann") as searcher:
        searcher.add_documents(docs)
        assert "d1" in nearest(searcher, docs[1])
    assert os.path.exists(f"{path}.ann")

    loads = []
    original = AnnIndex.load.__func__

    def spy(cls, *args, **kwargs):
        loaded = original(cls, *args, **kwargs)
        loads.append(loaded is not None)
        return loaded

    monkeypatch.setattr(AnnIndex, "load", classmethod(spy))
    with HybridSearcher(path, vector_index="ann") as again:
        assert "d1" in nearest(again, docs[1])
    assert loads == [True]


def test_graph_is_rebuilt_when_the_database_changed_underneath(tmp_path):
    path = tmp_path / "idx.db"
    docs = make_docs(100)
    with HybridSearcher(path, vector_index="ann") as searcher:
        searcher.add_documents(docs)
        nearest(searcher, docs[0])
    newcomer = make_docs(1, start=500)[0]
    with HybridSearcher(path, vector_index="exact") as exact:
        exact.add_documents([newcomer])
    with HybridSearcher(path, vector_index="ann") as again:
        assert "d500" in nearest(again, newcomer)
        assert "d0" in nearest(again, docs[0])


@pytest.mark.parametrize("damage", ["delete", "corrupt"])
def test_missing_or_corrupt_graph_is_rebuilt(tmp_path, damage):
    path = tmp_path / "idx.db"
    docs = make_docs(100)
    with HybridSearcher(path, vector_index="ann") as searcher:
        searcher.add_documents(docs)
        nearest(searcher, docs[0])
    graph = f"{path}.ann"
    if damage == "delete":
        os.remove(graph)
    else:
        with open(graph, "wb") as handle:
            handle.write(b"garbage")
    with HybridSearcher(path, vector_index="ann") as again:
        assert "d7" in nearest(again, docs[7])


def test_in_memory_index_never_writes_a_graph(tmp_path):
    with HybridSearcher(vector_index="ann") as searcher:
        searcher.add_documents(make_docs(20))
        searcher.flush()
    assert list(tmp_path.iterdir()) == []


def test_auto_uses_ann_from_the_threshold_and_exact_below_it():
    docs = make_docs(12)
    with HybridSearcher(ann_threshold=10) as big:
        big.add_documents(docs)
        nearest(big, docs[0])
        assert isinstance(big._dense, AnnIndex)
    with HybridSearcher(ann_threshold=100) as small:
        small.add_documents(docs)
        nearest(small, docs[0])
        assert isinstance(small._dense, ExactIndex)
    with HybridSearcher(vector_index="exact", ann_threshold=1) as forced:
        forced.add_documents(docs)
        nearest(forced, docs[0])
        assert isinstance(forced._dense, ExactIndex)


def test_auto_switches_to_ann_when_the_index_grows_past_the_threshold():
    with HybridSearcher(ann_threshold=10) as searcher:
        searcher.add_documents(make_docs(4))
        nearest(searcher, make_docs(4)[0])
        assert isinstance(searcher._dense, ExactIndex)
        searcher.add_documents(make_docs(20, start=100))
        later = make_docs(20, start=100)[3]
        assert "d103" in nearest(searcher, later)
        assert isinstance(searcher._dense, AnnIndex)


def test_graph_is_rebuilt_once_too_many_keys_were_removed(monkeypatch):
    monkeypatch.setattr(AnnIndex, "needs_compaction", property(lambda self: self.ghosts >= 3))
    docs = make_docs(50)
    with HybridSearcher(vector_index="ann") as searcher:
        searcher.add_documents(docs)
        nearest(searcher, docs[0])
        first_graph = searcher._dense
        searcher.delete(["d1", "d2", "d3"])
        assert searcher._dense is None
        assert "d0" in nearest(searcher, docs[0])
        assert searcher._dense is not first_graph
        assert isinstance(searcher._dense, AnnIndex)
        assert searcher._dense.ghosts == 0


def test_invalid_vector_index_option():
    with pytest.raises(ValueError, match="vector_index"):
        HybridSearcher(vector_index="hnsw")  # type: ignore[arg-type]
