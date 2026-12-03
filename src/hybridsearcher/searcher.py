"""HybridSearcher: the one class users touch. It wires the other modules together."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterable, Mapping
from types import TracebackType
from typing import Any

from hybridsearcher import lexical
from hybridsearcher.analysis import get_analyzer, resolve_language
from hybridsearcher.errors import DocumentNotFoundError
from hybridsearcher.filters import Filter, compile_filter
from hybridsearcher.store import MEMORY, Store
from hybridsearcher.types import Document, SearchResult

DEFAULT_LANGUAGE = "en"


class HybridSearcher:
    """A searchable collection of documents stored in a single SQLite file.

    Changes are written to disk immediately; there is no save step. Reopen the same path
    to get the same index back. Use ``":memory:"`` for a throwaway index.

    ``language`` is the default language of documents that do not name their own. It is
    stored in the index, so reopening a path without it keeps the previous default.
    The object is safe to share between threads.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] = MEMORY,
        *,
        language: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._store = Store(path)
        try:
            stored = self._store.get_meta("language")
            self._language = resolve_language(language or stored or DEFAULT_LANGUAGE)
            if self._language != stored:
                with self._store.transaction():
                    self._store.set_meta("language", self._language)
        except Exception:
            self._store.close()
            raise

    # -- lifecycle -----------------------------------------------------------------

    def close(self) -> None:
        """Release the database. The object cannot be used afterwards."""
        with self._lock:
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

    # -- documents -----------------------------------------------------------------

    def add_documents(self, documents: Iterable[Document | Mapping[str, Any]]) -> int:
        """Index documents, given as Document objects or dicts with ``id`` and ``text``.

        All documents are added or none are: a duplicate id raises DuplicateDocumentError
        and leaves the index unchanged. Returns the number of documents added.
        """
        prepared = [Document.coerce(document) for document in documents]
        if not prepared:
            return 0
        with self._lock:
            analyzed = []
            for document in prepared:
                language = resolve_language(document.language or self._language)
                analyzed.append((document, language, get_analyzer(language).terms(document.text)))
            with self._store.transaction():
                for document, language, terms in analyzed:
                    self._store.insert(
                        document.id, document.text, language, document.metadata, terms
                    )
        return len(prepared)

    def update(
        self,
        doc_id: str,
        *,
        text: str | None = None,
        metadata: dict[str, Any] | None = None,
        language: str | None = None,
    ) -> None:
        """Change a document. Fields left as None keep their value; metadata is replaced."""
        with self._lock:
            existing = self._store.get(doc_id)
            if existing is None:
                raise DocumentNotFoundError(f"no document with id {doc_id!r}")
            new_text = existing.text if text is None else text
            new_language = existing.language if language is None else resolve_language(language)
            new_metadata = existing.metadata if metadata is None else metadata
            terms = get_analyzer(new_language).terms(new_text)
            with self._store.transaction():
                self._store.update(existing.rowid, new_text, new_language, new_metadata, terms)

    def delete(self, ids: str | Iterable[str]) -> int:
        """Delete documents by id. Unknown ids are ignored. Returns how many were removed."""
        id_list = [ids] if isinstance(ids, str) else list(ids)
        with self._lock, self._store.transaction():
            return len(self._store.delete(id_list))

    def get(self, doc_id: str) -> Document | None:
        """Return the stored document, or None."""
        with self._lock:
            stored = self._store.get(doc_id)
        if stored is None:
            return None
        return Document(stored.id, stored.text, stored.metadata, stored.language)

    # -- search --------------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        filter: Filter | None = None,
        language: str | None = None,
    ) -> list[SearchResult]:
        """BM25 search, best match first.

        The query is analyzed in every language present in the index, or only in
        ``language`` when given, so one index can hold documents in several languages.
        ``filter`` restricts results by metadata, see :mod:`hybridsearcher.filters`.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        condition, params = compile_filter(filter)
        with self._lock:
            languages = (
                [resolve_language(language)]
                if language
                else self._store.languages() or [self._language]
            )
            terms = [term for code in languages for term in get_analyzer(code).terms(query)]
            hits = lexical.search(self._store, terms, top_k, condition, params)
            documents = self._store.fetch([rowid for rowid, _ in hits])
        return [
            SearchResult(doc.id, doc.text, score, doc.metadata)
            for rowid, score in hits
            if (doc := documents.get(rowid)) is not None
        ]
