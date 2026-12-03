"""hybridsearcher: hybrid search that does not assume English."""

from hybridsearcher.embedding import Embedder, FastEmbedEmbedder
from hybridsearcher.errors import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    HybridSearcherError,
    IndexMismatchError,
    MissingDependencyError,
    SQLiteCapabilityError,
    UnsupportedLanguageError,
)
from hybridsearcher.searcher import HybridSearcher
from hybridsearcher.types import Document, Explain, SearchResult

__version__ = "0.1.0"

__all__ = [
    "Document",
    "DocumentNotFoundError",
    "DuplicateDocumentError",
    "Embedder",
    "Explain",
    "FastEmbedEmbedder",
    "HybridSearcher",
    "HybridSearcherError",
    "IndexMismatchError",
    "MissingDependencyError",
    "SQLiteCapabilityError",
    "SearchResult",
    "UnsupportedLanguageError",
    "__version__",
]
