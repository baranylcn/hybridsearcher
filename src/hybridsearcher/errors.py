"""Exception hierarchy. Everything raised on purpose derives from HybridSearcherError."""

from __future__ import annotations


class HybridSearcherError(Exception):
    """Base class for all errors raised by hybridsearcher."""


class MissingDependencyError(HybridSearcherError, ImportError):
    """An optional dependency is needed for the requested feature."""

    def __init__(self, package: str, extra: str, feature: str) -> None:
        super().__init__(
            f"{feature} needs the optional dependency '{package}'. "
            f"Install it with: pip install 'hybridsearcher[{extra}]'"
        )


class IndexMismatchError(HybridSearcherError):
    """The index on disk is incompatible with the requested configuration."""


class SQLiteCapabilityError(HybridSearcherError):
    """The Python build of SQLite lacks a required feature (FTS5 or JSON1)."""


class UnsupportedLanguageError(HybridSearcherError, ValueError):
    """The language code has no analyzer."""


class DuplicateDocumentError(HybridSearcherError, ValueError):
    """A document with this id already exists."""


class DocumentNotFoundError(HybridSearcherError, LookupError):
    """No document with this id exists."""
