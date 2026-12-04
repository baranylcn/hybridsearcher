"""SQLite storage: documents, FTS5 terms, vectors and index settings.

SQLite is the single source of truth. Vectors are stored as opaque bytes so this module
never needs numpy. Methods do not commit on their own; wrap related changes in
:meth:`Store.transaction`.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybridsearcher.errors import (
    DuplicateDocumentError,
    IndexMismatchError,
    SQLiteCapabilityError,
)

SCHEMA_VERSION = 1
MEMORY = ":memory:"
_CHUNK = 500

_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE docs (
    rowid INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL,
    language TEXT NOT NULL,
    metadata TEXT NOT NULL
);
CREATE INDEX docs_language ON docs (language);
CREATE VIRTUAL TABLE fts USING fts5(terms, tokenize='ascii');
CREATE VIRTUAL TABLE fts_vocab USING fts5vocab(fts, 'row');
CREATE TABLE vectors (rowid INTEGER PRIMARY KEY, vec BLOB NOT NULL);
"""


@dataclass(frozen=True, slots=True)
class StoredDocument:
    """A document as stored, with its internal integer key."""

    rowid: int
    id: str
    text: str
    language: str
    metadata: dict[str, Any]


def _chunks(items: Sequence[Any]) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), _CHUNK):
        yield items[start : start + _CHUNK]


def _placeholders(count: int) -> str:
    return ", ".join("?" * count)


def _row_to_document(row: tuple[Any, ...]) -> StoredDocument:
    rowid, doc_id, text, language, metadata = row
    return StoredDocument(rowid, doc_id, text, language, json.loads(metadata))


class Store:
    """Thin wrapper over one SQLite database. Not thread-safe on its own."""

    def __init__(self, path: str | os.PathLike[str] = MEMORY) -> None:
        self.path = os.fspath(path)
        self.in_memory = self.path == MEMORY
        if not self.in_memory:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._doc_count: int | None = None
        self._languages: set[str] | None = None
        self._frequencies: dict[str, int] = {}
        self._frequencies_at = 0
        try:
            self._check_capabilities()
            if not self.in_memory:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
            self._open_schema()
        except Exception:
            self._conn.close()
            raise

    # -- lifecycle -----------------------------------------------------------------

    def _check_capabilities(self) -> None:
        try:
            self._conn.execute("CREATE VIRTUAL TABLE temp.fts_probe USING fts5(x)")
            self._conn.execute("DROP TABLE temp.fts_probe")
        except sqlite3.OperationalError as error:
            raise SQLiteCapabilityError(
                "this Python build of SQLite has no FTS5 support, which hybridsearcher needs"
            ) from error
        try:
            self._conn.execute("SELECT json_extract('{}', '$')")
        except sqlite3.OperationalError as error:
            raise SQLiteCapabilityError(
                "this Python build of SQLite has no JSON support, which hybridsearcher needs"
            ) from error

    def _open_schema(self) -> None:
        tables = {
            name
            for (name,) in self._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if not tables:
            self._conn.executescript(_SCHEMA)
            self.set_meta("schema_version", str(SCHEMA_VERSION))
            self._conn.commit()
            return
        if "meta" not in tables or "docs" not in tables:
            raise IndexMismatchError(f"{self.path} is not a hybridsearcher index")
        version = self.get_meta("schema_version")
        if version != str(SCHEMA_VERSION):
            raise IndexMismatchError(
                f"{self.path} uses schema version {version}, this release supports "
                f"version {SCHEMA_VERSION}"
            )

    def close(self) -> None:
        if not self.in_memory:
            with suppress(sqlite3.Error):
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Commit on success, roll back on error. Do not nest."""
        try:
            with self._conn:
                yield
        except BaseException:
            # Cached values may include rolled-back changes.
            self._doc_count = None
            self._languages = None
            raise

    # -- settings ------------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else row[0]

    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    # -- documents -----------------------------------------------------------------

    def insert(
        self,
        doc_id: str,
        text: str,
        language: str,
        metadata: dict[str, Any],
        terms: Sequence[str],
    ) -> int:
        """Insert a document and its terms, returning the new rowid."""
        try:
            cursor = self._conn.execute(
                "INSERT INTO docs (id, text, language, metadata) VALUES (?, ?, ?, ?)",
                (doc_id, text, language, json.dumps(metadata, ensure_ascii=False)),
            )
        except sqlite3.IntegrityError as error:
            raise DuplicateDocumentError(f"document {doc_id!r} already exists") from error
        rowid = cursor.lastrowid
        assert rowid is not None
        if self._doc_count is not None:
            self._doc_count += 1
        if self._languages is not None:
            self._languages.add(language)
        self._conn.execute("INSERT INTO fts (rowid, terms) VALUES (?, ?)", (rowid, " ".join(terms)))
        return rowid

    def update(
        self,
        rowid: int,
        text: str,
        language: str,
        metadata: dict[str, Any],
        terms: Sequence[str],
    ) -> None:
        """Replace the stored fields and terms of an existing document."""
        previous = self._conn.execute(
            "SELECT language FROM docs WHERE rowid = ?", (rowid,)
        ).fetchone()
        if previous is not None and previous[0] != language:
            self._languages = None  # the old language may have no documents left
        self._conn.execute(
            "UPDATE docs SET text = ?, language = ?, metadata = ? WHERE rowid = ?",
            (text, language, json.dumps(metadata, ensure_ascii=False), rowid),
        )
        self._conn.execute("UPDATE fts SET terms = ? WHERE rowid = ?", (" ".join(terms), rowid))

    def delete(self, doc_ids: Sequence[str]) -> list[int]:
        """Delete documents by id, with their terms and vectors. Returns removed rowids."""
        rowids: list[int] = []
        for chunk in _chunks(list(doc_ids)):
            rows = self._conn.execute(
                f"SELECT rowid FROM docs WHERE id IN ({_placeholders(len(chunk))})", chunk
            )
            rowids.extend(rowid for (rowid,) in rows)
        for chunk in _chunks(rowids):
            marks = _placeholders(len(chunk))
            self._conn.execute(f"DELETE FROM docs WHERE rowid IN ({marks})", chunk)
            self._conn.execute(f"DELETE FROM fts WHERE rowid IN ({marks})", chunk)
            self._conn.execute(f"DELETE FROM vectors WHERE rowid IN ({marks})", chunk)
        if self._doc_count is not None:
            self._doc_count -= len(rowids)
        if rowids:
            self._languages = None  # the last document of a language may be gone
        return rowids

    def get(self, doc_id: str) -> StoredDocument | None:
        row = self._conn.execute(
            "SELECT rowid, id, text, language, metadata FROM docs WHERE id = ?", (doc_id,)
        ).fetchone()
        return None if row is None else _row_to_document(row)

    def fetch(self, rowids: Sequence[int]) -> dict[int, StoredDocument]:
        """Load documents by rowid. Missing rowids are omitted."""
        found: dict[int, StoredDocument] = {}
        for chunk in _chunks(rowids):
            rows = self._conn.execute(
                "SELECT rowid, id, text, language, metadata FROM docs "
                f"WHERE rowid IN ({_placeholders(len(chunk))})",
                chunk,
            )
            for row in rows:
                found[row[0]] = _row_to_document(row)
        return found

    def count(self) -> int:
        """Number of documents. Counted once, then tracked, because COUNT(*) scans."""
        if self._doc_count is None:
            count: int = self._conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
            self._doc_count = count
        return self._doc_count

    def languages(self) -> list[str]:
        """Languages present in the index, sorted. Cached because every search asks."""
        if self._languages is None:
            rows = self._conn.execute("SELECT DISTINCT language FROM docs")
            self._languages = {language for (language,) in rows}
        return sorted(self._languages)

    def filter_rowids(self, condition: str, params: Sequence[Any]) -> list[int]:
        """Rowids of documents matching a compiled metadata filter condition."""
        rows = self._conn.execute(f"SELECT d.rowid FROM docs d WHERE {condition}", list(params))
        return [rowid for (rowid,) in rows]

    # -- lexical search ------------------------------------------------------------

    def fts_search(
        self, match: str, limit: int, condition: str = "1", params: Sequence[Any] = ()
    ) -> list[tuple[int, float]]:
        """BM25 search. Returns ``(rowid, score)`` best-first; higher scores are better."""
        rows = self._conn.execute(
            "SELECT f.rowid, f.rank FROM fts f JOIN docs d ON d.rowid = f.rowid "
            f"WHERE fts MATCH ? AND {condition} ORDER BY f.rank LIMIT ?",
            [match, *params, limit],
        ).fetchall()
        return [(rowid, -rank) for rowid, rank in rows]

    def document_frequencies(self, terms: Sequence[str]) -> dict[str, int]:
        """How many documents contain each term. Cached, and allowed to go a little stale.

        Reading a frequent term's frequency walks its whole posting list, so results are
        remembered. The cache is dropped once the collection has grown or shrunk by a
        quarter, which is far more often than frequencies change enough to matter.
        """
        total = self.count()
        if abs(total - self._frequencies_at) > 0.25 * max(self._frequencies_at, 1):
            self._frequencies = {}
            self._frequencies_at = total
        missing = [term for term in dict.fromkeys(terms) if term not in self._frequencies]
        for chunk in _chunks(missing):
            rows = self._conn.execute(
                f"SELECT term, doc FROM fts_vocab WHERE term IN ({_placeholders(len(chunk))})",
                chunk,
            )
            found = dict(rows)
            for term in chunk:
                self._frequencies[term] = found.get(term, 0)
        return {term: self._frequencies[term] for term in terms}

    # -- vectors -------------------------------------------------------------------

    def put_vectors(self, rowids: Sequence[int], blobs: Sequence[bytes]) -> None:
        self._conn.executemany(
            "INSERT OR REPLACE INTO vectors (rowid, vec) VALUES (?, ?)",
            zip(rowids, blobs, strict=True),
        )

    def delete_vectors(self, rowids: Sequence[int]) -> None:
        for chunk in _chunks(rowids):
            self._conn.execute(
                f"DELETE FROM vectors WHERE rowid IN ({_placeholders(len(chunk))})", chunk
            )

    def vector_count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]

    def get_vectors(self, rowids: Sequence[int]) -> dict[int, bytes]:
        found: dict[int, bytes] = {}
        for chunk in _chunks(rowids):
            rows = self._conn.execute(
                f"SELECT rowid, vec FROM vectors WHERE rowid IN ({_placeholders(len(chunk))})",
                chunk,
            )
            found.update(rows)
        return found

    def iter_vectors(self, batch_size: int = 10_000) -> Iterator[tuple[list[int], list[bytes]]]:
        """Stream every stored vector as ``(rowids, blobs)`` batches, ordered by rowid."""
        cursor = self._conn.execute("SELECT rowid, vec FROM vectors ORDER BY rowid")
        while batch := cursor.fetchmany(batch_size):
            yield [row[0] for row in batch], [row[1] for row in batch]
