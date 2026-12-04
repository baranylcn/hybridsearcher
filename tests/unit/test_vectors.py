import pytest

np = pytest.importorskip("numpy")

from hybridsearcher.vectors import (  # noqa: E402
    ExactIndex,
    from_blobs,
    normalize_rows,
    to_blob,
)


def unit(*values):
    return normalize_rows([values])[0]


def test_normalize_rows_makes_unit_vectors_and_keeps_zero_rows():
    matrix = normalize_rows([[3.0, 4.0], [0.0, 0.0]])
    assert matrix[0] == pytest.approx([0.6, 0.8])
    assert matrix[1] == pytest.approx([0.0, 0.0])
    assert matrix.dtype == np.float32


def test_normalize_rows_does_not_modify_its_input():
    original = np.array([[3.0, 4.0]], dtype=np.float32)
    normalize_rows(original)
    assert original[0].tolist() == [3.0, 4.0]


def test_blob_roundtrip():
    vectors = normalize_rows([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])
    blobs = [to_blob(row) for row in vectors]
    assert all(len(blob) == 12 for blob in blobs)
    assert from_blobs(blobs, 3) == pytest.approx(vectors)
    assert from_blobs([], 3).shape == (0, 3)


def make_index():
    index = ExactIndex(2)
    index.add([10, 20, 30], normalize_rows([[1, 0], [0, 1], [1, 1]]))
    return index


def test_search_orders_by_cosine():
    hits = make_index().search(unit(1, 0.1), 3)
    assert [key for key, _ in hits] == [10, 30, 20]
    assert hits[0][1] > hits[1][1] > hits[2][1]


def test_search_truncates_to_k_and_handles_small_indexes():
    index = make_index()
    assert len(index.search(unit(1, 0), 2)) == 2
    assert len(index.search(unit(1, 0), 50)) == 3
    assert index.search(unit(1, 0), 0) == []
    assert ExactIndex(2).search(unit(1, 0), 5) == []


def test_search_restricted_to_allowed_keys():
    hits = make_index().search(unit(1, 0), 3, allowed=[20, 30])
    assert [key for key, _ in hits] == [30, 20]
    assert make_index().search(unit(1, 0), 3, allowed=[]) == []


def test_remove_deletes_keys_and_ignores_unknown_ones():
    index = make_index()
    assert index.remove([20, 999]) == 1
    assert len(index) == 2
    assert [key for key, _ in index.search(unit(0, 1), 5)] == [30, 10]


def test_adding_an_existing_key_replaces_its_vector():
    index = make_index()
    index.add([10], normalize_rows([[0, 1]]))
    assert len(index) == 3
    assert index.search(unit(0, 1), 1)[0][1] == pytest.approx(1.0)
    assert [key for key, _ in index.search(unit(1, 0), 3)][-1] == 10


def test_index_grows_past_its_initial_capacity():
    index = ExactIndex(4)
    rng = np.random.default_rng(0)
    vectors = normalize_rows(rng.standard_normal((500, 4)))
    index.add(range(500), vectors)
    assert len(index) == 500
    best = index.search(vectors[123], 1)[0]
    assert best[0] == 123
    assert best[1] == pytest.approx(1.0, abs=1e-5)


def test_shape_mismatches_are_rejected():
    index = make_index()
    with pytest.raises(ValueError, match="shape"):
        index.add([1], normalize_rows([[1, 2, 3]]))
    with pytest.raises(ValueError, match="dimension"):
        index.search(unit(1, 2, 3), 1)


def test_remove_keeps_every_surviving_vector_attached_to_its_key():
    rng = np.random.default_rng(5)
    vectors = normalize_rows(rng.standard_normal((200, 8)))
    index = ExactIndex(8)
    index.add(range(200), vectors)
    doomed = [0, 1, 50, 198, 199, 100, 101, 102]
    assert index.remove(doomed) == len(doomed)
    assert len(index) == 200 - len(doomed)
    for key in range(200):
        hits = index.search(vectors[key], 1)
        if key in doomed:
            assert hits[0][0] not in doomed
        else:
            assert hits[0][0] == key
            assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_remove_everything_and_reuse():
    index = make_index()
    assert index.remove([10, 20, 30]) == 3
    assert len(index) == 0
    assert index.search(unit(1, 0), 3) == []
    index.add([7], normalize_rows([[1, 0]]))
    assert [key for key, _ in index.search(unit(1, 0), 3)] == [7]
