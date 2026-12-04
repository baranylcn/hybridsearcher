"""HybridSearcher: the one class users touch. It wires the other modules together."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Iterable, Mapping, Sequence
from importlib.util import find_spec
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, cast

from hybridsearcher import evaluate as evaluation
from hybridsearcher import fusion, lexical
from hybridsearcher.analysis import get_analyzer, resolve_language
from hybridsearcher.analysis.languages import strategy_for
from hybridsearcher.embedding import Embedder, FastEmbedEmbedder, as_embedder
from hybridsearcher.errors import (
    DocumentNotFoundError,
    HybridSearcherError,
    IndexMismatchError,
    MissingDependencyError,
)
from hybridsearcher.filters import Filter, compile_filter
from hybridsearcher.store import MEMORY, Store
from hybridsearcher.types import Document, Explain, SearchResult

if TYPE_CHECKING:
    from hybridsearcher.vectors import Matrix, VectorIndex

DEFAULT_LANGUAGE = "en"
Mode = Literal["hybrid", "lexical", "dense"]
VectorIndexKind = Literal["auto", "exact", "ann"]
_MODES = ("hybrid", "lexical", "dense")
_INDEX_KINDS = ("auto", "exact", "ann")
# Each retriever hands this many candidates to rank fusion, at least.
_MIN_CANDIDATES = 50
# Strategies whose index terms are syllables or bigrams: frequent terms stay in the query.
_UNPRUNED_STRATEGIES = frozenset({"bigram", "plain"})


def _fusion_weights(weights: Mapping[str, float] | None) -> tuple[float, float]:
    """Validate ``weights`` and return the (lexical, dense) factors."""
    if weights is None:
        return 1.0, 1.0
    unknown = set(weights) - {"lexical", "dense"}
    if unknown:
        raise ValueError(f"weights keys must be 'lexical' or 'dense', got {sorted(unknown)}")
    lexical_weight = float(weights.get("lexical", 1.0))
    dense_weight = float(weights.get("dense", 1.0))
    for value in (lexical_weight, dense_weight):
        if not math.isfinite(value) or value < 0:
            raise ValueError("weights must be finite and not negative")
    if lexical_weight == 0 and dense_weight == 0:
        raise ValueError("at least one weight must be positive")
    return lexical_weight, dense_weight


class HybridSearcher:
    """A searchable collection of documents stored in a single SQLite file.

    Changes are written to disk immediately; there is no save step. Reopen the same path
    to get the same index back. Use ``":memory:"`` for a throwaway index.

    ``embedder`` is a fastembed model name or any object implementing
    :class:`~hybridsearcher.embedding.Embedder`. Without one, the index is lexical-only
    unless documents bring their own vectors. ``language`` is the default language of
    documents that do not name their own; ``rrf_k`` is the RRF constant. Embedder and
    language are stored in the index, so reopening a path without them keeps the earlier
    settings.

    Dense search is exact (brute force, fast to a few hundred thousand vectors) unless
    ``vector_index`` says otherwise: ``"ann"`` always uses an approximate USearch graph,
    ``"auto"`` switches to it from ``ann_threshold`` vectors on when usearch is
    installed. The graph is a cache kept next to the database as ``<path>.ann`` and is
    rebuilt from the database whenever it is missing or out of date.

    The object is safe to share between threads.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] = MEMORY,
        *,
        embedder: str | Embedder | None = None,
        language: str | None = None,
        rrf_k: int = 60,
        vector_index: VectorIndexKind = "auto",
        ann_threshold: int = 250_000,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1")
        if vector_index not in _INDEX_KINDS:
            raise ValueError(f"vector_index must be one of {_INDEX_KINDS}, got {vector_index!r}")
        self._lock = threading.RLock()
        self._rrf_k = rrf_k
        self._vector_index = vector_index
        self._ann_threshold = ann_threshold
        self._dense: VectorIndex | None = None
        self._dim: int | None = None
        self._saved_version: str | None = None
        self._store = Store(path)
        self._ann_path = None if self._store.in_memory else f"{self._store.path}.ann"
        try:
            stored = self._store.get_meta("language")
            self._language = resolve_language(language or stored or DEFAULT_LANGUAGE)
            if self._language != stored:
                with self._store.transaction():
                    self._store.set_meta("language", self._language)
            self._embedder = self._resolve_embedder(embedder)
        except Exception:
            self._store.close()
            raise

    def _resolve_embedder(self, embedder: str | Embedder | None) -> Embedder | None:
        stored_name = self._store.get_meta("embedder")
        if embedder is None:
            if stored_name and self._store.get_meta("embedder_kind") == "fastembed":
                return FastEmbedEmbedder(stored_name)
            return None
        resolved = as_embedder(embedder)
        if stored_name and stored_name != resolved.name:
            raise IndexMismatchError(
                f"this index was built with embedder {stored_name!r}, not {resolved.name!r}. "
                "Vectors from different models are not comparable; create a new index."
            )
        return resolved

    # -- lifecycle -----------------------------------------------------------------

    def flush(self) -> None:
        """Write the approximate-search graph to disk so the next open can reuse it.

        Documents and vectors are always saved immediately; only this cache needs
        flushing, and :meth:`close` does it. Does nothing for in-memory or exact indexes.
        """
        with self._lock:
            if self._ann_path is None or self._dense is None:
                return
            from hybridsearcher.vectors import AnnIndex

            index = self._dense
            version = self._store.get_meta("vector_version")
            if not isinstance(index, AnnIndex) or version is None:
                return
            if version == self._saved_version and os.path.exists(self._ann_path):
                return
            index.save(self._ann_path)
            with self._store.transaction():
                self._store.set_meta("ann_version", version)
                self._store.set_meta("ann_ghosts", str(index.ghosts))
            self._saved_version = version

    def close(self) -> None:
        """Release the database, saving the search graph first. Unusable afterwards."""
        with self._lock:
            self.flush()
            self._store.close()

    def __enter__(self) -> HybridSearcher:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __len__(self) -> int:
        with self._lock:
            return self._store.count()

    def __contains__(self, doc_id: object) -> bool:
        with self._lock:
            return isinstance(doc_id, str) and self._store.get(doc_id) is not None

    # -- dense plumbing ------------------------------------------------------------

    @staticmethod
    def _vectors_module():
        try:
            from hybridsearcher import vectors
        except ImportError as error:
            raise MissingDependencyError("numpy", "dense", "Dense search") from error
        return vectors

    def _dimension(self) -> int | None:
        if self._dim is None:
            value = self._store.get_meta("dimension")
            self._dim = int(value) if value else None
        return self._dim

    def _wants_ann(self, count: int) -> bool:
        if self._vector_index == "exact":
            return False
        if self._vector_index == "ann":
            return True
        return count >= self._ann_threshold and find_spec("usearch") is not None

    def _dense_index(self) -> VectorIndex | None:
        """The in-memory vector index, built from the store on first use."""
        if self._dense is None:
            dimension = self._dimension()
            if dimension is None:
                return None
            module = self._vectors_module()
            count = self._store.vector_count()
            index: VectorIndex
            if self._wants_ann(count):
                index = self._load_ann(module, dimension, count)
            else:
                index = module.ExactIndex(dimension)
            if len(index) == 0 and count:
                for rowids, blobs in self._store.iter_vectors():
                    index.add(rowids, module.from_blobs(blobs, dimension))
            self._dense = index
        return self._dense

    def _load_ann(self, module, dimension: int, count: int) -> VectorIndex:
        """A saved graph when it matches the database, otherwise an empty new one."""
        version = self._store.get_meta("vector_version")
        if (
            self._ann_path is not None
            and version is not None
            and os.path.exists(self._ann_path)
            and self._store.get_meta("ann_version") == version
        ):
            ghosts = int(self._store.get_meta("ann_ghosts") or 0)
            saved = module.AnnIndex.load(self._ann_path, dimension, ghosts=ghosts)
            if saved is not None and len(saved) == count:
                self._saved_version = version
                return saved
        return module.AnnIndex(dimension)

    def _prepare_vectors(self, documents: Sequence[Document]) -> list[Matrix | None]:
        """Unit-length vectors aligned with ``documents``: supplied, embedded, or None."""
        missing = [i for i, document in enumerate(documents) if document.vector is None]
        if len(missing) == len(documents) and (self._embedder is None or not documents):
            return [None] * len(documents)
        module = self._vectors_module()
        prepared: list[Matrix | None] = [None] * len(documents)
        for i, document in enumerate(documents):
            if document.vector is not None:
                prepared[i] = module.normalize_rows(document.vector)[0]
        if self._embedder is not None and missing:
            embedded = module.normalize_rows(
                self._embedder.embed_documents([documents[i].text for i in missing])
            )
            if len(embedded) != len(missing):
                raise HybridSearcherError("the embedder returned the wrong number of vectors")
            for i, row in zip(missing, embedded, strict=True):
                prepared[i] = row
        self._check_dimensions(prepared)
        return prepared

    def _check_dimensions(self, prepared: Sequence[Matrix | None]) -> None:
        dimensions = {vector.shape[0] for vector in prepared if vector is not None}
        if len(dimensions) > 1:
            raise ValueError("vectors in one batch must share a dimension")
        stored = self._dimension()
        if dimensions and stored is not None and dimensions != {stored}:
            raise ValueError(
                f"vector dimension {dimensions.pop()} does not match this index ({stored})"
            )

    @staticmethod
    def _pairs(
        rowids: Sequence[int], prepared: Sequence[Matrix | None]
    ) -> list[tuple[int, Matrix]]:
        """The ``(rowid, vector)`` pairs that actually have a vector."""
        return [
            (rowid, vector)
            for rowid, vector in zip(rowids, prepared, strict=True)
            if vector is not None
        ]

    def _write_vectors(self, rowids: Sequence[int], prepared: Sequence[Matrix | None]) -> None:
        """Persist vectors and the settings they imply. Call inside a transaction."""
        pairs = self._pairs(rowids, prepared)
        if not pairs:
            return
        module = self._vectors_module()
        self._store.put_vectors(
            [rowid for rowid, _ in pairs], [module.to_blob(vector) for _, vector in pairs]
        )
        self._bump_vector_version()
        if self._store.get_meta("dimension") is None:
            self._store.set_meta("dimension", str(pairs[0][1].shape[0]))
        if self._embedder is not None and self._store.get_meta("embedder") is None:
            kind = "fastembed" if isinstance(self._embedder, FastEmbedEmbedder) else "custom"
            self._store.set_meta("embedder", self._embedder.name)
            self._store.set_meta("embedder_kind", kind)

    def _bump_vector_version(self) -> None:
        """Mark the stored vectors as changed, which invalidates a saved graph."""
        version = int(self._store.get_meta("vector_version") or 0) + 1
        self._store.set_meta("vector_version", str(version))

    def _drop_dense_if_stale(self) -> None:
        """Forget the in-memory index when a better one should be built on next use."""
        index = self._dense
        if index is None:
            return
        compact = getattr(index, "needs_compaction", False)
        is_ann = hasattr(index, "needs_compaction")
        if compact or (not is_ann and self._wants_ann(len(index))):
            self._dense = None

    def _index_vectors(self, rowids: Sequence[int], prepared: Sequence[Matrix | None]) -> None:
        """Mirror committed vectors into the in-memory index, if it is loaded."""
        self._dim = None
        pairs = self._pairs(rowids, prepared)
        if self._dense is None or not pairs:
            return
        import numpy as np

        self._dense.add([rowid for rowid, _ in pairs], np.stack([vector for _, vector in pairs]))
        self._drop_dense_if_stale()

    # -- documents -----------------------------------------------------------------

    def add_documents(self, documents: Iterable[Document | Mapping[str, Any]]) -> int:
        """Index documents, given as Document objects or dicts with ``id`` and ``text``.

        Documents without a ``vector`` are embedded when an embedder is configured and
        stay lexical-only otherwise. All documents are added or none are: a duplicate id
        raises DuplicateDocumentError and leaves the index unchanged. Returns the number
        of documents added.
        """
        prepared = [Document.coerce(document) for document in documents]
        if not prepared:
            return 0
        with self._lock:
            analyzed = []
            for document in prepared:
                language = resolve_language(document.language or self._language)
                analyzed.append((document, language, get_analyzer(language).terms(document.text)))
            vectors = self._prepare_vectors(prepared)
            with self._store.transaction():
                rowids = [
                    self._store.insert(
                        document.id, document.text, language, document.metadata, terms
                    )
                    for document, language, terms in analyzed
                ]
                self._write_vectors(rowids, vectors)
            self._index_vectors(rowids, vectors)
        return len(prepared)

    def update(
        self,
        doc_id: str,
        *,
        text: str | None = None,
        metadata: dict[str, Any] | None = None,
        language: str | None = None,
        vector: Sequence[float] | None = None,
    ) -> None:
        """Change a document. Fields left as None keep their value; metadata is replaced.

        Changing ``text`` re-embeds the document when an embedder is configured. Without
        one, a document that has a vector needs a new ``vector`` along with the new text,
        because the old one would no longer describe it.
        """
        with self._lock:
            existing = self._store.get(doc_id)
            if existing is None:
                raise DocumentNotFoundError(f"no document with id {doc_id!r}")
            new_text = existing.text if text is None else text
            new_language = existing.language if language is None else resolve_language(language)
            new_metadata = existing.metadata if metadata is None else metadata
            terms = get_analyzer(new_language).terms(new_text)
            prepared: list[Matrix | None] = [None]
            if vector is not None or (text is not None and text != existing.text):
                if (
                    vector is None
                    and self._embedder is None
                    and existing.rowid in self._store.get_vectors([existing.rowid])
                ):
                    raise HybridSearcherError(
                        f"document {doc_id!r} has a vector that its new text no longer "
                        "describes; pass vector= with the new text"
                    )
                prepared = self._prepare_vectors([Document(doc_id, new_text, vector=vector)])
            with self._store.transaction():
                self._store.update(existing.rowid, new_text, new_language, new_metadata, terms)
                self._write_vectors([existing.rowid], prepared)
            self._index_vectors([existing.rowid], prepared)

    def delete(self, ids: str | Iterable[str]) -> int:
        """Delete documents by id. Unknown ids are ignored. Returns how many were removed."""
        id_list = [ids] if isinstance(ids, str) else list(ids)
        with self._lock:
            with self._store.transaction():
                rowids = self._store.delete(id_list)
                if rowids and self._dimension() is not None:
                    self._bump_vector_version()
            if self._dense is not None:
                self._dense.remove(rowids)
                self._drop_dense_if_stale()
        return len(rowids)

    def get(self, doc_id: str) -> Document | None:
        """Return the stored document, or None."""
        with self._lock:
            stored = self._store.get(doc_id)
        if stored is None:
            return None
        return Document(stored.id, stored.text, stored.metadata, stored.language)

    # -- search --------------------------------------------------------------------

    def _choose_mode(self, mode: Mode | None, query_vector: Sequence[float] | None) -> Mode:
        if mode is not None:
            if mode not in _MODES:
                raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
            return mode
        can_embed = query_vector is not None or self._embedder is not None
        return "hybrid" if can_embed and self._dimension() is not None else "lexical"

    def _query_vector(self, query: str, query_vector: Sequence[float] | None) -> Matrix:
        module = self._vectors_module()
        if query_vector is not None:
            return module.normalize_rows(query_vector)[0]
        if self._embedder is None:
            stored = self._store.get_meta("embedder")
            if stored:
                hint = f"this index was built with embedder {stored!r}; pass it as embedder="
            else:
                hint = "pass embedder= when creating the searcher"
            raise HybridSearcherError(
                f"dense search needs a query vector. {hint}, or give query_vector=."
            )
        return module.normalize_rows(self._embedder.embed_query(query))[0]

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        filter: Filter | None = None,
        mode: Mode | None = None,
        query_vector: Sequence[float] | None = None,
        language: str | None = None,
        explain: bool = False,
        weights: Mapping[str, float] | None = None,
    ) -> list[SearchResult]:
        """Search, best match first.

        ``mode`` picks the retrievers: ``"lexical"`` (BM25), ``"dense"`` (cosine) or
        ``"hybrid"`` (both, fused with RRF). By default it is hybrid when a query vector
        can be produced and the index holds vectors, lexical otherwise. ``score`` is the
        RRF score for hybrid, the BM25 score or cosine for single modes.

        The query is analyzed in every language present in the index, or only in
        ``language`` when given, so one index can hold documents in several languages.
        ``filter`` restricts results by metadata, see :mod:`hybridsearcher.filters`.
        ``explain=True`` fills ``SearchResult.explain`` with each retriever's rank and score.

        ``weights`` sets how much each retriever counts in hybrid fusion, for example
        ``{"dense": 2}`` to trust the vectors twice as much as BM25. Keys are ``"lexical"``
        and ``"dense"``; a missing key is 1. Without it both count equally.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        fusion_weights = _fusion_weights(weights)
        condition, params = compile_filter(filter)
        with self._lock:
            chosen = self._choose_mode(mode, query_vector)
            limit = top_k if chosen != "hybrid" else max(top_k * 4, _MIN_CANDIDATES)
            lexical_hits: list[tuple[int, float]] = []
            dense_hits: list[tuple[int, float]] = []
            if chosen in ("lexical", "hybrid"):
                languages = (
                    [resolve_language(language)]
                    if language
                    else self._store.languages() or [self._language]
                )
                terms: list[str] = []
                keep: set[str] = set()
                for code in languages:
                    found = get_analyzer(code).terms(query)
                    terms.extend(found)
                    if strategy_for(code).kind in _UNPRUNED_STRATEGIES:
                        keep.update(found)
                lexical_hits = lexical.search(self._store, terms, limit, condition, params, keep)
            if chosen in ("dense", "hybrid"):
                vector = self._query_vector(query, query_vector)
                index = self._dense_index()
                if index is not None:
                    allowed = self._store.filter_rowids(condition, params) if filter else None
                    dense_hits = index.search(vector, limit, allowed)
            if chosen == "lexical":
                ranked = lexical_hits
            elif chosen == "dense":
                ranked = dense_hits
            else:
                fused = fusion.rrf(
                    [[rowid for rowid, _ in lexical_hits], [rowid for rowid, _ in dense_hits]],
                    self._rrf_k,
                    fusion_weights,
                )
                ranked = fused
            top = ranked[:top_k]
            documents = self._store.fetch([rowid for rowid, _ in top])
        lexical_info = {rowid: (rank, score) for rank, (rowid, score) in enumerate(lexical_hits, 1)}
        dense_info = {rowid: (rank, score) for rank, (rowid, score) in enumerate(dense_hits, 1)}
        results = []
        for rowid, score in top:
            document = documents.get(rowid)
            if document is None:
                continue
            why = None
            if explain:
                lex_rank, lex_score = lexical_info.get(rowid, (None, None))
                den_rank, den_score = dense_info.get(rowid, (None, None))
                why = Explain(lex_rank, lex_score, den_rank, den_score)
            results.append(SearchResult(document.id, document.text, score, document.metadata, why))
        return results

    def evaluate(
        self,
        judgments: evaluation.Judgments,
        *,
        k: int = 10,
        modes: Sequence[Mode] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> evaluation.Evaluation:
        """Compare search modes on your own labelled queries.

        ``judgments`` maps each query to the ids of its relevant documents, or to
        ``{id: grade}`` for graded relevance. Reports recall@k, nDCG@k and MRR@k per mode.
        By default it scores lexical search, plus dense and hybrid when queries can be
        embedded. ``weights`` applies to the hybrid mode, see :meth:`search`.
        """
        _fusion_weights(weights)
        if modes is None:
            with self._lock:
                can_embed = self._embedder is not None and self._dimension() is not None
            modes = ("lexical", "dense", "hybrid") if can_embed else ("lexical",)

        def ranked_ids(query: str, mode: str) -> list[str]:
            results = self.search(query, top_k=k, mode=cast(Mode, mode), weights=weights)
            return [result.id for result in results]

        return evaluation.evaluate(ranked_ids, judgments, modes, k)
