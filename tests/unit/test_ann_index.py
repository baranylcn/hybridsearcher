import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("usearch")

from hybridsearcher.vectors import AnnIndex, ExactIndex, normalize_rows  # noqa: E402

DIM = 32


@pytest.fixture(scope="module")
def vectors():
    rng = np.random.default_rng(7)
    return normalize_rows(rng.standard_normal((2000, DIM)))


@pytest.fixture
def index(vectors):
    ann = AnnIndex(DIM)
    ann.add(range(len(vectors)), vectors)
    return ann


def test_finds_a_stored_vector_as_its_own_nearest_neighbour(index, vectors):
    key, score = index.search(vectors[42], 1)[0]
    assert key == 42
    assert score == pytest.approx(1.0, abs=1e-4)


def test_recall_against_exact_search(index, vectors):
    exact = ExactIndex(DIM)
    exact.add(range(len(vectors)), vectors)
    rng = np.random.default_rng(11)
    queries = normalize_rows(rng.standard_normal((30, DIM)))
    hits = total = 0
    for query in queries:
        truth = {key for key, _ in exact.search(query, 10)}
        found = {key for key, _ in index.search(query, 10)}
        hits += len(truth & found)
        total += 10
    assert hits / total >= 0.9


def test_remove_counts_ghosts_and_hides_keys(index, vectors):
    assert index.remove([42, 43, 99999]) == 2
    assert index.ghosts == 2
    assert len(index) == len(vectors) - 2
    assert 42 not in {key for key, _ in index.search(vectors[42], 10)}
    assert index.remove([42]) == 0


def test_adding_an_existing_key_replaces_it(index, vectors):
    index.add([42], vectors[7:8])
    assert len(index) == len(vectors)
    assert index.search(vectors[7], 1)[0][1] == pytest.approx(1.0, abs=1e-4)
    assert index.ghosts == 1


def test_compaction_threshold():
    ann = AnnIndex(4, compact_ratio=0.5, compact_min=3)
    ann.add(range(10), normalize_rows(np.random.default_rng(0).standard_normal((10, 4))))
    ann.remove([0, 1])
    assert not ann.needs_compaction
    ann.remove([2, 3, 4])
    assert ann.needs_compaction


def test_small_filter_is_scored_exactly(index, vectors):
    allowed = [10, 20, 30, 40]
    hits = index.search(vectors[20], 3, allowed=allowed)
    assert hits[0][0] == 20
    assert {key for key, _ in hits} <= set(allowed)
    assert len(hits) == 3
    assert index.search(vectors[20], 3, allowed=[]) == []
    assert index.search(vectors[20], 3, allowed=[99999]) == []


def test_loose_filter_widens_the_search(index, vectors):
    allowed = [key for key in range(len(vectors)) if key % 2 == 0]
    hits = index.search(vectors[11], 10, allowed=allowed)
    assert len(hits) == 10
    assert all(key % 2 == 0 for key, _ in hits)


def test_save_and_load_roundtrip(index, vectors, tmp_path):
    path = tmp_path / "graph.ann"
    index.save(path)
    loaded = AnnIndex.load(path, DIM, ghosts=5)
    assert loaded is not None
    assert len(loaded) == len(vectors)
    assert loaded.ghosts == 5
    assert loaded.search(vectors[3], 1)[0][0] == 3


def test_load_rejects_missing_corrupt_or_mismatched_files(index, tmp_path):
    assert AnnIndex.load(tmp_path / "missing.ann", DIM) is None
    corrupt = tmp_path / "corrupt.ann"
    corrupt.write_bytes(b"not a graph")
    assert AnnIndex.load(corrupt, DIM) is None
    good = tmp_path / "good.ann"
    index.save(good)
    assert AnnIndex.load(good, DIM + 1) is None


def test_shape_errors(index):
    with pytest.raises(ValueError, match="shape"):
        index.add([1], normalize_rows([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="dimension"):
        index.search(normalize_rows([[1.0, 2.0]])[0], 1)


def test_small_graphs_always_find_their_own_vectors():
    """Regression: USearch's parallel insert left small graphs with unreachable keys."""
    for seed in range(25):
        rng = np.random.default_rng(seed)
        vectors = normalize_rows(rng.standard_normal((100, 16)))
        index = AnnIndex(16)
        index.add(range(100), vectors)
        for key in range(100):
            assert key in {found for found, _ in index.search(vectors[key], 5)}, (seed, key)
