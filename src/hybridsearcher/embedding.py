"""Embedding providers.

An embedder turns text into vectors. The built-in one runs ONNX models through
fastembed, with no PyTorch. fastembed is imported, and a model downloaded, only when the
first text is embedded; constructing an embedder is free.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol

from hybridsearcher.errors import MissingDependencyError

if TYPE_CHECKING:
    from numpy.typing import NDArray


class Embedder(Protocol):
    """Anything with a stable ``name`` that can embed documents and queries.

    ``name`` is stored in the index; opening the index with an embedder of a different
    name is refused, because the vectors would not be comparable.
    """

    name: str

    def embed_documents(self, texts: Sequence[str]) -> NDArray[Any]:
        """Embed passages. Returns an array of shape ``(len(texts), dimension)``."""
        ...

    def embed_query(self, text: str) -> NDArray[Any]:
        """Embed a search query. Returns an array of shape ``(dimension,)``."""
        ...


def e5_prefixes(model_name: str) -> tuple[str, str]:
    """Return the ``(query, passage)`` prefixes a model expects, empty when it needs none.

    E5 models are trained with ``query: `` and ``passage: `` prefixes and lose accuracy
    without them.
    """
    if "e5" in model_name.lower():
        return "query: ", "passage: "
    return "", ""


class FastEmbedEmbedder:
    """Embeddings from a fastembed ONNX model, loaded on first use."""

    def __init__(
        self,
        model_name: str,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
        batch_size: int = 32,
    ) -> None:
        self.name = model_name
        self._cache_dir = cache_dir
        self._threads = threads
        self._batch_size = batch_size
        self._query_prefix, self._passage_prefix = e5_prefixes(model_name)
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as error:
                raise MissingDependencyError("fastembed", "embed", "Local embeddings") from error
            self._model = TextEmbedding(
                model_name=self.name, cache_dir=self._cache_dir, threads=self._threads
            )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> NDArray[Any]:
        import numpy as np

        model = self._load()
        prefixed = [self._passage_prefix + text for text in texts]
        return np.asarray(list(model.passage_embed(prefixed, batch_size=self._batch_size)))

    def embed_query(self, text: str) -> NDArray[Any]:
        import numpy as np

        model = self._load()
        return np.asarray(next(iter(model.query_embed(self._query_prefix + text))))


def as_embedder(spec: str | Embedder) -> Embedder:
    """Accept a fastembed model name or any object implementing :class:`Embedder`."""
    return FastEmbedEmbedder(spec) if isinstance(spec, str) else spec
