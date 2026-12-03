"""Dense vector indexes over L2-normalized float32 vectors (cosine similarity).

Needs numpy. The searcher imports this module lazily so lexical-only use never loads it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
        """Delete keys, ignoring unknown ones. Returns how many were removed."""
        key_array = np.fromiter(keys, dtype=np.int64)
        drop = np.isin(self._keys[: self._size], key_array)
        removed = int(drop.sum())
        if removed:
            keep = ~drop
            kept = int(keep.sum())
            self._vectors[:kept] = self._vectors[: self._size][keep]
            self._keys[:kept] = self._keys[: self._size][keep]
            self._size = kept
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
        scores = vectors @ query
        k = min(k, len(keys))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(keys[i]), float(scores[i])) for i in top]
