"""Local SQLite storage and space-scoped full-text retrieval."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Iterator, Sequence
from uuid import uuid4


_MAX_RESULTS = 100


@dataclass(frozen=True)
class SearchResult:
    """One FTS5 passage with source and knowledge-space provenance."""

    chunk_id: str
    source_id: str
    space_id: str
    title: str
    text: str
    score: float


class KnowledgeStore:
    """Persist knowledge spaces and search their source passages locally."""

    def __init__(self, database_path: str | Path):
        # ":memory:" uses a named shared-cache database so connections opened
        # between operations can still observe the same data.
        supplied_path = str(database_path)
        self._uri = supplied_path == ":memory:"
        self.database_path = (
            f"file:nexa-{uuid4().hex}?mode=memory&cache=shared"
            if self._uri
            else supplied_path
        )
        self._memory_anchor = (
            sqlite3.connect(self.database_path, uri=True, timeout=5)
            if self._uri
            else None
        )
        if not self._uri:
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            self.database_path, timeout=5, uri=self._uri
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        try:
            with self._connection() as connection:
                connection.executescript(
                    """
                    -- Knowledge spaces are the top-level isolation boundary.
                    CREATE TABLE IF NOT EXISTS spaces (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS sources (
                        id TEXT PRIMARY KEY,
                        space_id TEXT NOT NULL REFERENCES spaces(id) ON DELETE CASCADE,
                        title TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        source_type TEXT NOT NULL DEFAULT 'text',
                        location TEXT,
                        content_hash TEXT
                    );
                    CREATE TABLE IF NOT EXISTS chunks (
                        id TEXT PRIMARY KEY,
                        source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                        position INTEGER NOT NULL,
                        content TEXT NOT NULL
                    );
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunk_search USING fts5(
                        chunk_id UNINDEXED,
                        space_id UNINDEXED,
                        content
                    );
                    -- Keep the FTS index synchronized as source chunks change.
                    CREATE TRIGGER IF NOT EXISTS chunks_search_insert
                    AFTER INSERT ON chunks BEGIN
                        INSERT INTO chunk_search(chunk_id, space_id, content)
                        SELECT NEW.id, sources.space_id, NEW.content
                        FROM sources WHERE sources.id = NEW.source_id;
                    END;
                    CREATE TRIGGER IF NOT EXISTS chunks_search_delete
                    AFTER DELETE ON chunks BEGIN
                        DELETE FROM chunk_search WHERE chunk_id = OLD.id;
                    END;
                    CREATE TRIGGER IF NOT EXISTS chunks_search_update
                    AFTER UPDATE OF source_id, content ON chunks BEGIN
                        DELETE FROM chunk_search WHERE chunk_id = OLD.id;
                        INSERT INTO chunk_search(chunk_id, space_id, content)
                        SELECT NEW.id, sources.space_id, NEW.content
                        FROM sources WHERE sources.id = NEW.source_id;
                    END;
                    """
                )
                source_columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(sources)").fetchall()
                }
                if "source_type" not in source_columns:
                    connection.execute(
                        "ALTER TABLE sources ADD COLUMN source_type TEXT NOT NULL DEFAULT 'text'"
                    )
                if "location" not in source_columns:
                    connection.execute("ALTER TABLE sources ADD COLUMN location TEXT")
                if "content_hash" not in source_columns:
                    connection.execute("ALTER TABLE sources ADD COLUMN content_hash TEXT")
        except sqlite3.OperationalError as error:
            if "fts5" in str(error).lower():
                raise RuntimeError(
                    "Nexa requires SQLite with FTS5 support for local search."
                ) from error
            raise

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_space(self, name: str, space_id: str | None = None) -> str:
        """Create a named space and return its stable identifier."""
        name = name.strip()
        if not name:
            raise ValueError("Space name must not be empty.")
        identifier = space_id or str(uuid4())
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO spaces (id, name, created_at) VALUES (?, ?, ?)",
                (identifier, name, self._timestamp()),
            )
        return identifier

    def list_spaces(self) -> list[dict[str, str]]:
        """List spaces deterministically for UI or evaluation consumers."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, name, created_at FROM spaces ORDER BY created_at, id"
            ).fetchall()
        return [dict(row) for row in rows]

    def add_source(
        self,
        space_id: str,
        title: str,
        chunks: Sequence[str],
        source_id: str | None = None,
        chunk_ids: Sequence[str] | None = None,
        source_type: str = "text",
        location: str | None = None,
        content_hash: str | None = None,
    ) -> str:
        """Persist a source and all of its ordered chunks in one transaction."""
        title = title.strip()
        if not title:
            raise ValueError("Source title must not be empty.")
        if not chunks or any(not text.strip() for text in chunks):
            raise ValueError("A source must contain non-empty text chunks.")
        if chunk_ids is not None and (
            len(chunk_ids) != len(chunks)
            or any(not identifier for identifier in chunk_ids)
            or len(set(chunk_ids)) != len(chunk_ids)
        ):
            raise ValueError("Chunk IDs must be unique and match the chunk count.")
        identifier = source_id or str(uuid4())
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM spaces WHERE id = ?", (space_id,)
            ).fetchone() is None:
                raise KeyError(f"Unknown knowledge space: {space_id}")
            connection.execute(
                "INSERT INTO sources "
                "(id, space_id, title, created_at, source_type, location, content_hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    identifier,
                    space_id,
                    title,
                    self._timestamp(),
                    source_type,
                    location,
                    content_hash,
                ),
            )
            connection.executemany(
                "INSERT INTO chunks (id, source_id, position, content) "
                "VALUES (?, ?, ?, ?)",
                [
                    (
                        chunk_ids[position] if chunk_ids is not None else str(uuid4()),
                        identifier,
                        position,
                        text,
                    )
                    for position, text in enumerate(chunks)
                ],
            )
        return identifier

    def delete_source(self, source_id: str) -> bool:
        """Delete a source; its chunks and FTS rows are removed by cascades/triggers."""
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM sources WHERE id = ?", (source_id,))
        return cursor.rowcount > 0

    def get_source(self, source_id: str) -> dict[str, str | None] | None:
        """Return persisted source provenance, or None when it does not exist."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, space_id, title, created_at, source_type, location, content_hash
                FROM sources WHERE id = ?
                """,
                (source_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_sources(self, space_id: str) -> list[dict[str, str | None]]:
        """List sources for one known space in deterministic creation order."""
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM spaces WHERE id = ?", (space_id,)
            ).fetchone() is None:
                raise KeyError(f"Unknown knowledge space: {space_id}")
            rows = connection.execute(
                """
                SELECT id, space_id, title, created_at, source_type, location, content_hash
                FROM sources WHERE space_id = ? ORDER BY created_at, id
                """,
                (space_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_space(self, space_id: str) -> bool:
        """Delete a space and cascade-delete all of its sources and chunks."""
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM spaces WHERE id = ?", (space_id,))
        return cursor.rowcount > 0

    def search(
        self, query: str, space_ids: Sequence[str], limit: int = 5
    ) -> list[SearchResult]:
        """Search only known selected spaces and return ranked passage provenance."""
        selected_spaces = tuple(dict.fromkeys(space_ids))
        if not selected_spaces:
            raise ValueError("Select at least one knowledge space to search.")
        if len(selected_spaces) > 100:
            raise ValueError("A search can include at most 100 knowledge spaces.")
        if not 1 <= limit <= _MAX_RESULTS:
            raise ValueError(f"Search limit must be between 1 and {_MAX_RESULTS}.")

        with self._connection() as connection:
            existing_spaces = connection.execute(
                f"SELECT id FROM spaces WHERE id IN ({','.join('?' for _ in selected_spaces)})",
                selected_spaces,
            ).fetchall()
            if len(existing_spaces) != len(selected_spaces):
                raise KeyError("One or more selected knowledge spaces do not exist.")

            terms = re.findall(r"[^\W_]+", query, flags=re.UNICODE)
            if not terms:
                return []
            # Quote every extracted term so punctuation cannot alter FTS syntax.
            match_query = " OR ".join(f'"{term}"' for term in terms)
            rows = connection.execute(
                f"""
                SELECT chunk_search.chunk_id, chunk_search.space_id,
                       sources.id AS source_id, sources.title, chunks.content,
                       bm25(chunk_search) AS score
                FROM chunk_search
                JOIN chunks ON chunks.id = chunk_search.chunk_id
                JOIN sources ON sources.id = chunks.source_id
                WHERE chunk_search MATCH ?
                  AND chunk_search.space_id IN ({','.join('?' for _ in selected_spaces)})
                ORDER BY score, chunk_search.chunk_id
                LIMIT ?
                """,
                (match_query, *selected_spaces, limit),
            ).fetchall()
        return [
            SearchResult(
                chunk_id=row["chunk_id"],
                source_id=row["source_id"],
                space_id=row["space_id"],
                title=row["title"],
                text=row["content"],
                score=row["score"],
            )
            for row in rows
        ]
