"""Public data types."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_DOCUMENT_FIELDS = frozenset({"id", "text", "metadata", "language", "vector"})


@dataclass(frozen=True, slots=True)
class Document:
    """A document to index.

    ``language`` overrides the index default for this document. ``vector`` is an
    optional precomputed embedding; when absent and an embedder is configured, the
    embedder computes it.
    """

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    language: str | None = None
    vector: Sequence[float] | None = None

    @classmethod
    def coerce(cls, value: Document | Mapping[str, Any]) -> Document:
        """Build a Document from a Document or a plain mapping, validating fields."""
        if isinstance(value, Document):
            doc = value
        else:
            unknown = set(value) - _DOCUMENT_FIELDS
            if unknown:
                raise TypeError(f"unknown document fields: {sorted(unknown)}")
            if "id" not in value or "text" not in value:
                raise TypeError("a document needs 'id' and 'text'")
            doc = cls(
                id=value["id"],
                text=value["text"],
                metadata=dict(value.get("metadata") or {}),
                language=value.get("language"),
                vector=value.get("vector"),
            )
        if not isinstance(doc.id, str) or not doc.id:
            raise TypeError("document id must be a non-empty string")
        if not isinstance(doc.text, str):
            raise TypeError("document text must be a string")
        return doc


@dataclass(frozen=True, slots=True)
class Explain:
    """Per-retriever ranks (1-based) and raw scores behind a result.

    A field is None when that retriever did not return the document.
    """

    lexical_rank: int | None = None
    lexical_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One search hit. ``score`` is RRF for hybrid, BM25 or cosine for single modes."""

    id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    explain: Explain | None = None
