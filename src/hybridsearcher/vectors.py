"""Dense vector indexes over L2-normalized float32 vectors (cosine similarity).

Needs numpy. The searcher imports this module lazily so lexical-only use never loads it.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hybridsearcher.errors import MissingDependencyError

Matrix = NDArray[np.float32]
Keys = NDArray[np.int64]

_DTYPE = np.dtype("<f4")


def normalize_rows(vectors: ArrayLike) -> Matrix:
    """Return a float32 copy with every row scaled to unit length; zero rows stay zero."""
    matrix = np.array(vectors, dtype=np.float32, ndmin=2)
    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2-D array")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def to_blob(vector: Matrix) -> bytes:
    """Serialize one vector as little-endian float32 bytes."""
    return vector.astype(_DTYPE, copy=False).tobytes()


def from_blobs(blobs: Sequence[bytes], dimension: int) -> Matrix:
    """Rebuild a ``(len(blobs), dimension)`` matrix from serialized vectors."""
    if not blobs:
        return np.empty((0, dimension), dtype=np.float32)
    flat = np.frombuffer(b"".join(blobs), dtype=_DTYPE)
    return flat.reshape(len(blobs), dimension).astype(np.float32, copy=False)


class VectorIndex(Protocol):
    """What the searcher needs from a vector index. Keys are integer rowids."""

    dimension: int

    def __len__(self) -> int: ...

    def add(self, keys: Iterable[int], vectors: Matrix) -> None:
        """Insert normalized vectors; a key that is already present is replaced."""
        ...

    def remove(self, keys: Iterable[int]) -> int:
        """Delete keys, ignoring unknown ones. Returns how many were removed."""
        ...

    def search(
        self, query: Matrix, k: int, allowed: Iterable[int] | None = None
    ) -> list[tuple[int, float]]:
        """Top-``k`` ``(key, cosine)`` pairs best-first, optionally limited to ``allowed``."""
        ...


def _top_k(keys: Keys, scores: NDArray[np.float32], k: int) -> list[tuple[int, float]]:
    """The ``k`` highest scores as ``(key, score)``, best-first."""
    k = min(k, len(keys))
    if k <= 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top], kind="stable")]
    return [(int(keys[i]), float(scores[i])) for i in top]


class ExactIndex:
    """Brute-force cosine search. Exact results, fast up to a few hundred thousand vectors."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._vectors: Matrix = np.empty((64, dimension), dtype=np.float32)
        self._keys: Keys = np.empty(64, dtype=np.int64)
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def _reserve(self, extra: int) -> None:
        needed = self._size + extra
        capacity = len(self._keys)
        if needed <= capacity:
            return
        while capacity < needed:
            capacity *= 2
        vectors = np.empty((capacity, self.dimension), dtype=np.float32)
        keys = np.empty(capacity, dtype=np.int64)
        vectors[: self._size] = self._vectors[: self._size]
        keys[: self._size] = self._keys[: self._size]
        self._vectors, self._keys = vectors, keys

    def add(self, keys: Iterable[int], vectors: Matrix) -> None:
        """Insert normalized vectors. A key that is already present is replaced."""
        key_array = np.fromiter(keys, dtype=np.int64)
        if vectors.shape != (len(key_array), self.dimension):
            raise ValueError(
                f"expected vectors of shape ({len(key_array)}, {self.dimension}), "
                f"got {vectors.shape}"
            )
        if self._size:
            self.remove(key_array)
        self._reserve(len(key_array))
        end = self._size + len(key_array)
        self._vectors[self._size : end] = vectors
        self._keys[self._size : end] = key_array
        self._size = end

    def remove(self, keys: Iterable[int]) -> int:
        """Delete keys, ignoring unknown ones. Returns how many were removed.

        Holes are filled with rows taken from the end, so the cost follows the number of
        keys removed rather than the size of the index. Row order is not preserved.
        """
        key_array = np.fromiter(keys, dtype=np.int64)
        drop = np.isin(self._keys[: self._size], key_array)
        removed = int(drop.sum())
        if removed:
            new_size = self._size - removed
            holes = np.flatnonzero(drop[:new_size])
            movers = new_size + np.flatnonzero(~drop[new_size:])
            self._vectors[holes] = self._vectors[movers]
            self._keys[holes] = self._keys[movers]
            self._size = new_size
        return removed

    def search(
        self, query: Matrix, k: int, allowed: Iterable[int] | None = None
    ) -> list[tuple[int, float]]:
        """Top-``k`` ``(key, cosine)`` pairs, best-first, optionally limited to ``allowed`` keys."""
        if query.shape != (self.dimension,):
            raise ValueError(f"expected a query of dimension {self.dimension}, got {query.shape}")
        keys = self._keys[: self._size]
        vectors = self._vectors[: self._size]
        if allowed is not None:
            positions = np.flatnonzero(np.isin(keys, np.fromiter(allowed, dtype=np.int64)))
            keys, vectors = keys[positions], vectors[positions]
        if k <= 0 or len(keys) == 0:
            return []
        return _top_k(keys, vectors @ query, k)


# Filters that keep at most this many keys are scored exactly instead of through the graph.
_EXACT_SUBSET = 2048

# USearch inserts a batch on all cores. Measured on random vectors, that damages small
# graphs: about 1.5% of 100-vector indexes' keys could not find themselves, while one
# thread had none. At 100k vectors the parallel build is clean and five times faster.
_PARALLEL_BUILD_MIN = 5000


class AnnIndex:
    """Approximate cosine search with a USearch HNSW graph. Needs the ``ann`` extra.

    USearch marks removed keys as deleted but keeps their memory, so ``ghosts`` counts
    them. When :attr:`needs_compaction` turns true the owner should rebuild the index from
    the vectors in the store, which is always possible.
    """

    def __init__(
        self,
        dimension: int,
        *,
        ghosts: int = 0,
        compact_ratio: float = 0.2,
        compact_min: int = 1000,
    ) -> None:
        self.dimension = dimension
        self.ghosts = ghosts
        self._compact_ratio = compact_ratio
        self._compact_min = compact_min
        self._index: Any = self._new_index(dimension)

    @staticmethod
    def _new_index(dimension: int) -> Any:
        try:
            from usearch.index import Index
        except ImportError as error:
            raise MissingDependencyError("usearch", "ann", "Approximate search") from error
        return Index(ndim=dimension, metric="cos", dtype="f32")

    def __len__(self) -> int:
        return len(self._index)

    @property
    def needs_compaction(self) -> bool:
        """True when removed keys waste enough memory to justify a rebuild."""
        return self.ghosts >= self._compact_min and self.ghosts > self._compact_ratio * len(self)

    def add(self, keys: Iterable[int], vectors: Matrix) -> None:
        key_array = np.fromiter(keys, dtype=np.uint64)
        if vectors.shape != (len(key_array), self.dimension):
            raise ValueError(
                f"expected vectors of shape ({len(key_array)}, {self.dimension}), "
                f"got {vectors.shape}"
            )
        if len(self._index) and len(key_array):
            self.remove(key_array)
        if len(key_array) < _PARALLEL_BUILD_MIN:
            self._index.add(key_array, vectors, threads=1)
        else:
            self._index.add(key_array, vectors)

    def remove(self, keys: Iterable[int]) -> int:
        key_array = np.fromiter(keys, dtype=np.uint64)
        if len(key_array) == 0 or len(self._index) == 0:
            return 0
        present = key_array[np.asarray(self._index.contains(key_array), dtype=bool)]
        if len(present) == 0:
            return 0
        self._index.remove(present)
        self.ghosts += len(present)
        return len(present)

    def _graph_search(self, query: Matrix, count: int) -> list[tuple[int, float]]:
        matches = self._index.search(query, count)
        return [
            (int(key), 1.0 - float(distance))
            for key, distance in zip(matches.keys, matches.distances, strict=True)
        ]

    def search(
        self, query: Matrix, k: int, allowed: Iterable[int] | None = None
    ) -> list[tuple[int, float]]:
        if query.shape != (self.dimension,):
            raise ValueError(f"expected a query of dimension {self.dimension}, got {query.shape}")
        total = len(self._index)
        if k <= 0 or total == 0:
            return []
        if allowed is None:
            return self._graph_search(query, min(k, total))
        allowed_keys = np.unique(np.fromiter(allowed, dtype=np.uint64))
        if len(allowed_keys) == 0:
            return []
        if len(allowed_keys) <= _EXACT_SUBSET:
            present = allowed_keys[np.asarray(self._index.contains(allowed_keys), dtype=bool)]
            if len(present) == 0:
                return []
            vectors = np.atleast_2d(np.asarray(self._index.get(present), dtype=np.float32))
            return _top_k(present.astype(np.int64), vectors @ query, k)
        # A loose filter: widen the graph search until enough allowed keys turn up.
        allowed_set = set(allowed_keys.tolist())
        fetch = min(total, max(k * 10, 100))
        while True:
            kept = [hit for hit in self._graph_search(query, fetch) if hit[0] in allowed_set]
            if len(kept) >= k or fetch >= total:
                return kept[:k]
            fetch = min(total, fetch * 4)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the graph to ``path``."""
        self._index.save(os.fspath(path))

    @classmethod
    def load(
        cls, path: str | os.PathLike[str], dimension: int, *, ghosts: int = 0
    ) -> AnnIndex | None:
        """Read a graph written by :meth:`save`, or None if it is unusable."""
        instance = cls(dimension, ghosts=ghosts)
        try:
            restored = instance._index.restore(os.fspath(path))
        except Exception:
            return None
        if restored is None or restored.ndim != dimension:
            return None
        instance._index = restored
        return instance
