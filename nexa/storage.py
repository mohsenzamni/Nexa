"""Local SQLite storage and space-scoped full-text retrieval.

Module purpose
--------------
This module is Nexa's persistence layer. It stores everything in a single
SQLite database file (SQLite is a small, serverless SQL database built into
Python's standard library as ``sqlite3``):

  * knowledge *spaces* (named, logical collections of material),
  * *sources* (documents) and their *chunks* (passages of text),
  * a full-text search index over the chunks (SQLite "FTS5"),
  * conversations, their turns, compaction summaries and per-turn activity,
  * user-confirmed *memories*, with full-text search as well.

Key design invariants (keep these true when changing the code)
--------------------------------------------------------------
  * Explicit scoping: every search/inspection call must be given at least one
    knowledge-space ID. There is never an implicit "search everything".
  * Fail closed: an empty scope, too many spaces, or an unknown space raises an
    exception instead of silently widening, narrowing, or ignoring the scope.
  * Provenance: every returned passage/memory carries the IDs that say where it
    came from (space, source, chunk), so callers can validate citations.
  * Spaces are logical boundaries enforced here in application code; they are
    not separate user accounts or separate databases.

Python notes for readers new to the language
--------------------------------------------
  * A triple-quoted string at the top of a module, class or function is a
    *docstring*: official documentation attached to that object (``help()``
    and IDEs display it). ``#`` starts a one-line comment that Python ignores.
  * Blocks are defined by indentation (there are no ``{ }`` braces).
"""

# ``from __future__ import annotations`` changes how *type hints* (the
# ``name: type`` annotations used throughout this file) are processed: they
# are stored as plain strings and not evaluated when the code runs. That lets
# us use newer syntax such as ``str | None`` ("a string or None") and refer to
# classes before they are defined, even on older Python versions. It has no
# effect on what the program does; type hints are documentation for humans and
# tools and are not enforced at runtime.
from __future__ import annotations

# ``from X import Y`` makes the name ``Y`` from module ``X`` available here.
# ``contextmanager`` is a *decorator* (see ``_connection`` below) that turns a
# generator function into something usable with a ``with`` statement.
from contextlib import contextmanager
# ``dataclass`` is a decorator that auto-generates boilerplate methods
# (constructor, equality, repr) for classes that mainly hold data.
from dataclasses import dataclass
from datetime import datetime, timezone
# ``import json`` makes the whole module available as ``json.<function>``.
import json
from pathlib import Path
# ``re`` is Python's regular-expression module (pattern matching on text).
import re
import sqlite3
# ``typing`` supplies names used only in type hints. ``Iterator`` = something
# you can loop over once; ``Sequence`` = an ordered, indexable collection such
# as a list or tuple.
from typing import Iterator, Sequence
# ``uuid4`` generates random unique identifiers (UUID version 4).
from uuid import uuid4


# A leading underscore is a naming convention meaning "private to this module";
# the value is not enforced by Python, it is just a signal. Constants are
# written in UPPER_CASE by convention. This caps how many rows one search may
# request, bounding the work and the amount of content returned.
_MAX_RESULTS = 100


# ``@dataclass(frozen=True)`` is a *decorator*: a ``@name`` line placed above a
# class or function that wraps/modifies it. Here it auto-writes ``__init__``
# (so ``SearchResult(chunk_id=..., ...)`` works), ``__eq__`` and ``__repr__``
# from the annotated fields below. ``frozen=True`` makes instances immutable:
# assigning to a field after creation raises an error. That is useful for
# records that represent facts which must not be altered after retrieval.
@dataclass(frozen=True)
class SearchResult:
    """One FTS5 passage with source and knowledge-space provenance."""

    # Each ``name: type`` line below declares a dataclass field and its type
    # hint. ``score`` is the relevance value from SQLite's bm25 ranking
    # function (in SQLite, *lower* (more negative) bm25 means a better match).
    chunk_id: str
    source_id: str
    space_id: str
    title: str
    text: str
    score: float


@dataclass(frozen=True)
class ConversationTurn:
    """One persisted turn in a selected knowledge space."""

    id: str
    conversation_id: str
    space_id: str
    # "user" or "assistant" (validated in ``add_conversation_turn``).
    role: str
    text: str
    # Zero-based order of the turn inside its conversation.
    position: int
    # ISO-8601 UTC timestamp text (see ``KnowledgeStore._timestamp``).
    created_at: str
    # ``dict[str, object] | None`` = a dictionary with string keys, or None.
    # ``= None`` gives the field a default, so callers may omit it. Fields
    # with defaults must come after fields without defaults in a dataclass.
    # Holds optional tool/agent activity, stored as JSON text in the database.
    activity: dict[str, object] | None = None


@dataclass(frozen=True)
class ConversationSummary:
    """A compacted summary that retains its covered turn range."""

    id: str
    conversation_id: str
    space_id: str
    text: str
    # Inclusive range of turn positions that this summary replaces in context.
    turn_start: int
    turn_end: int
    created_at: str


@dataclass(frozen=True)
class MemoryRecord:
    """A user-confirmed, provenance-linked fact scoped to one space."""

    id: str
    space_id: str
    text: str
    # How the memory was derived: "user", "turn", "source" or "summary".
    provenance_type: str
    # ``str | None``: an optional identifier of the provenance object.
    provenance_id: str | None
    created_at: str


class KnowledgeStore:
    """Persist knowledge spaces and search their source passages locally.

    A class bundles data and the functions (called *methods*) that operate on
    it. Create one with ``KnowledgeStore("path/to/file.db")``. Each method
    opens its own short-lived database connection, so the object itself holds
    only the database location and, for in-memory databases, one "anchor"
    connection that keeps the data alive.
    """

    def __init__(self, database_path: str | Path):
        """Set up the database location and create the schema if needed.

        ``__init__`` is Python's constructor, run when ``KnowledgeStore(...)``
        is called. ``self`` is the object being built (like ``this`` in other
        languages); it is passed explicitly as the first parameter of every
        instance method. ``str | Path`` in the hint means either type.
        """
        # ":memory:" uses a named shared-cache database so connections opened
        # between operations can still observe the same data.
        supplied_path = str(database_path)
        # Attributes starting with ``_`` are private by convention. ``_uri``
        # is True when we use SQLite's "URI" filename form (in-memory case).
        self._uri = supplied_path == ":memory:"
        # f-string: a string literal prefixed with ``f`` whose ``{...}`` parts
        # are replaced with the value of the expression inside. ``uuid4().hex``
        # is a random 32-character hex string, so each store gets its own
        # uniquely named in-memory database. The ``A if condition else B``
        # form is Python's conditional expression (like a ternary operator).
        self.database_path = (
            f"file:nexa-{uuid4().hex}?mode=memory&cache=shared"
            if self._uri
            else supplied_path
        )
        # An in-memory SQLite database vanishes when its last connection
        # closes. Because every operation opens and closes its own connection,
        # we keep this one connection open for the life of the store so the
        # data survives. ``uri=True`` lets SQLite interpret the "file:..."
        # name; ``timeout=5`` waits up to 5 seconds if the database is locked.
        self._memory_anchor = (
            sqlite3.connect(self.database_path, uri=True, timeout=5)
            if self._uri
            else None
        )
        # For a real file, make sure its parent directory exists first.
        # ``parents=True`` creates missing intermediate folders and
        # ``exist_ok=True`` means "no error if it already exists".
        if not self._uri:
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    # ``@contextmanager`` turns the generator function below into a *context
    # manager*, i.e. an object usable in a ``with`` statement:
    #     with self._connection() as connection: ...
    # Code before ``yield`` runs on entering the ``with`` block, the yielded
    # value becomes ``connection``, and code after ``yield`` (the ``finally``
    # part) runs when the block ends, even if an exception occurred. A
    # *generator* is a function that uses ``yield`` to hand out a value and
    # pause; ``Iterator[...]`` is the type hint Python uses for that.
    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success, roll back on error, then close."""
        connection = sqlite3.connect(
            self.database_path, timeout=5, uri=self._uri
        )
        # ``sqlite3.Row`` lets code read columns by name (``row["id"]``) and
        # convert rows to dictionaries with ``dict(row)``.
        connection.row_factory = sqlite3.Row
        # SQLite does NOT enforce foreign keys unless enabled per connection.
        # This is required for the ``ON DELETE CASCADE`` rules in the schema.
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            # A sqlite3 connection used in ``with`` is itself a transaction
            # context: it COMMITs when the block finishes normally and
            # ROLLBACKs if an exception escapes, so multi-statement operations
            # are all-or-nothing. (It does not close the connection; the
            # ``finally`` below does.)
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        """Create tables, indexes and triggers if absent; migrate old databases.

        ``-> None`` is a return-type hint meaning "returns nothing".
        """
        # ``try/except`` runs the block and, if the named exception type is
        # raised, jumps to the ``except`` handler at the bottom of this method.
        try:
            with self._connection() as connection:
                # ``executescript`` runs several SQL statements at once. The
                # script below is a plain triple-quoted string (so no comments
                # may be added inside it without changing the SQL text);
                # its structure is explained here instead:
                #
                # Tables (a relational "foreign key" says "this column must
                # match an id in another table"; ``ON DELETE CASCADE`` means
                # deleting the parent row automatically deletes child rows):
                #   spaces                 - the top-level isolation boundary.
                #   sources                - documents; belong to one space.
                #   chunks                 - ordered passages of a source;
                #                            deleted with their source.
                #   chunk_search           - an FTS5 *virtual table*: SQLite's
                #                            full-text search index. Columns
                #                            marked UNINDEXED are stored (so
                #                            we can filter/join on them) but
                #                            not searchable as words. Only
                #                            ``content`` is tokenised/searched.
                #                            ``space_id`` is copied in so a
                #                            search can be restricted to the
                #                            selected spaces.
                #   conversations          - chat sessions, each in one space.
                #   conversation_turns     - ordered user/assistant messages.
                #   conversation_summaries - compaction summaries recording
                #                            the covered turn range.
                #   conversation_turn_activity - optional JSON (as text) of
                #                            tool activity for a turn.
                #   memories               - explicit, user-confirmed facts
                #                            with provenance columns; their
                #                            source/turn/conversation links
                #                            also cascade on delete.
                #   memory_search          - FTS5 index over memory text.
                #
                # Triggers (SQL code the database runs automatically when rows
                # change; ``NEW`` / ``OLD`` refer to the inserted/updated row
                # and the previous/deleted row). They keep the FTS indexes in
                # sync with the real tables so the index never goes stale:
                #   chunks_search_insert / _delete / _update
                #   memories_search_insert / _delete
                # Because deleting a source cascades to its chunks, and each
                # deleted chunk fires the delete trigger, search entries for
                # deleted content disappear too.
                #
                # ``IF NOT EXISTS`` makes the script idempotent: running it on
                # an already-initialised database does nothing.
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
                    CREATE TABLE IF NOT EXISTS conversations (
                        id TEXT PRIMARY KEY,
                        space_id TEXT NOT NULL REFERENCES spaces(id) ON DELETE CASCADE,
                        title TEXT,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS conversation_turns (
                        id TEXT PRIMARY KEY,
                        conversation_id TEXT NOT NULL
                            REFERENCES conversations(id) ON DELETE CASCADE,
                        role TEXT NOT NULL,
                        text TEXT NOT NULL,
                        position INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS conversation_summaries (
                        id TEXT PRIMARY KEY,
                        conversation_id TEXT NOT NULL
                            REFERENCES conversations(id) ON DELETE CASCADE,
                        text TEXT NOT NULL,
                        turn_start INTEGER NOT NULL,
                        turn_end INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS conversation_turn_activity (
                        turn_id TEXT PRIMARY KEY
                            REFERENCES conversation_turns(id) ON DELETE CASCADE,
                        data TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS memories (
                        id TEXT PRIMARY KEY,
                        space_id TEXT NOT NULL REFERENCES spaces(id) ON DELETE CASCADE,
                        text TEXT NOT NULL,
                        provenance_type TEXT NOT NULL,
                        provenance_id TEXT,
                        source_id TEXT REFERENCES sources(id) ON DELETE CASCADE,
                        turn_id TEXT REFERENCES conversation_turns(id) ON DELETE CASCADE,
                        conversation_id TEXT
                            REFERENCES conversations(id) ON DELETE CASCADE,
                        created_at TEXT NOT NULL
                    );
                    CREATE VIRTUAL TABLE IF NOT EXISTS memory_search USING fts5(
                        memory_id UNINDEXED,
                        space_id UNINDEXED,
                        text
                    );
                    CREATE TRIGGER IF NOT EXISTS memories_search_insert
                    AFTER INSERT ON memories BEGIN
                        INSERT INTO memory_search(memory_id, space_id, text)
                        VALUES (NEW.id, NEW.space_id, NEW.text);
                    END;
                    CREATE TRIGGER IF NOT EXISTS memories_search_delete
                    AFTER DELETE ON memories BEGIN
                        DELETE FROM memory_search WHERE memory_id = OLD.id;
                    END;
                    """
                )
                # Lightweight migration: databases created by older versions
                # may lack columns added later. ``PRAGMA table_info`` lists a
                # table's columns (the name is in each row's "name" field).
                # The ``{ ... for row in ... }`` below is a *set
                # comprehension*: a compact loop that builds a set (an
                # unordered collection of unique values) of the column names.
                source_columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(sources)").fetchall()
                }
                # Add any missing column. SQLite's ``ALTER TABLE ... ADD
                # COLUMN`` leaves existing rows with the default/NULL.
                if "source_type" not in source_columns:
                    connection.execute(
                        "ALTER TABLE sources ADD COLUMN source_type TEXT NOT NULL DEFAULT 'text'"
                    )
                if "location" not in source_columns:
                    connection.execute("ALTER TABLE sources ADD COLUMN location TEXT")
                if "content_hash" not in source_columns:
                    connection.execute("ALTER TABLE sources ADD COLUMN content_hash TEXT")
        # ``except X as error`` catches exception type X and names it ``error``.
        # If SQLite was built without FTS5, creating the virtual table fails
        # with an OperationalError mentioning "fts5"; we translate that into a
        # clear message. ``raise ... from error`` chains the original error for
        # debugging; a bare ``raise`` re-raises other errors unchanged.
        except sqlite3.OperationalError as error:
            if "fts5" in str(error).lower():
                raise RuntimeError(
                    "Nexa requires SQLite with FTS5 support for local search."
                ) from error
            raise

    # ``@staticmethod`` marks a method that does not use ``self`` (or the
    # class); it is just a function namespaced inside the class, so there is
    # no ``self`` parameter.
    @staticmethod
    def _timestamp() -> str:
        """Return the current UTC time as an ISO-8601 string (sortable text)."""
        return datetime.now(timezone.utc).isoformat()

    def create_space(self, name: str, space_id: str | None = None) -> str:
        """Create a named space and return its stable identifier."""
        name = name.strip()
        # ``not name`` is True for an empty string (empty values are "falsy").
        # Rejecting blank names is input validation: fail loudly, early.
        if not name:
            raise ValueError("Space name must not be empty.")
        # ``a or b`` yields ``a`` if it is truthy (non-empty), otherwise ``b``:
        # use the caller-supplied ID, or generate a random UUID string.
        identifier = space_id or str(uuid4())
        with self._connection() as connection:
            # ``?`` placeholders are *parameterised* SQL: values are passed
            # separately in the tuple, never pasted into the SQL text. This
            # prevents SQL injection. ``(a, b, c)`` is a tuple (fixed list).
            connection.execute(
                "INSERT INTO spaces (id, name, created_at) VALUES (?, ?, ?)",
                (identifier, name, self._timestamp()),
            )
        return identifier

    def list_spaces(self) -> list[dict[str, str]]:
        """List spaces deterministically for UI or evaluation consumers."""
        with self._connection() as connection:
            # ``ORDER BY created_at, id`` gives a stable order (id breaks ties).
            rows = connection.execute(
                "SELECT id, name, created_at FROM spaces ORDER BY created_at, id"
            ).fetchall()
        # List comprehension: ``[expr for item in items]`` builds a new list by
        # applying ``expr`` to each item. ``dict(row)`` converts a database row
        # into a plain dictionary of column name -> value.
        return [dict(row) for row in rows]

    def rename_space(self, space_id: str, name: str) -> bool:
        """Rename a known space without changing its stable identifier."""
        name = name.strip()
        if not name:
            raise ValueError("Space name must not be empty.")
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE spaces SET name = ? WHERE id = ?", (name, space_id)
            )
        # ``rowcount`` is how many rows the statement changed; > 0 means the
        # space existed (returns True) and 0 means it was unknown (False).
        return cursor.rowcount > 0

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
        # Parameters with ``= None`` / ``= "text"`` are *optional*: callers may
        # omit them and the default is used. ``Sequence[str]`` accepts any
        # ordered collection of strings (list, tuple, ...).
        # Validate all inputs before touching the database (fail closed).
        title = title.strip()
        if not title:
            raise ValueError("Source title must not be empty.")
        # ``any(generator)`` is True if at least one item is truthy. The
        # ``(expr for x in xs)`` form is a *generator expression*, a lazy loop.
        # Here: reject no chunks, or any chunk that is blank/whitespace only.
        if not chunks or any(not text.strip() for text in chunks):
            raise ValueError("A source must contain non-empty text chunks.")
        # Caller-supplied chunk IDs must match the chunks one-to-one, be
        # non-empty and be unique. ``set(...)`` drops duplicates, so a set that
        # is shorter than the list means there were duplicates.
        if chunk_ids is not None and (
            len(chunk_ids) != len(chunks)
            or any(not identifier for identifier in chunk_ids)
            or len(set(chunk_ids)) != len(chunk_ids)
        ):
            raise ValueError("Chunk IDs must be unique and match the chunk count.")
        identifier = source_id or str(uuid4())
        # Everything inside this ``with`` is one transaction: either the
        # source and all of its chunks are saved, or (on any error) none are.
        with self._connection() as connection:
            # Fail closed on an unknown space. ``SELECT 1 ... fetchone()``
            # returns one row, or None when nothing matched.
            if connection.execute(
                "SELECT 1 FROM spaces WHERE id = ?", (space_id,)
            ).fetchone() is None:
                # ``f"...{space_id}"`` is an f-string (see ``__init__``).
                raise KeyError(f"Unknown knowledge space: {space_id}")
            # Adjacent string literals ("a" "b") are joined into one string at
            # compile time; this is just a way to wrap long SQL lines.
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
            # ``executemany`` runs one statement once per tuple in the list.
            # Inserting into ``chunks`` fires the ``chunks_search_insert``
            # trigger, which also adds each chunk to the FTS index.
            # The list comprehension builds one tuple per chunk; ``enumerate``
            # yields ``(index, item)`` pairs, giving each chunk its position.
            # ``A if cond else B`` picks the supplied ID or a new random UUID.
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
        # Conditional expression: a dict when a row was found, else None.
        return dict(row) if row is not None else None

    def list_sources(self, space_id: str) -> list[dict[str, str | None]]:
        """List sources for one known space in deterministic creation order."""
        with self._connection() as connection:
            # Unknown space -> error, rather than an empty list that could be
            # mistaken for "known space with no sources".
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

    def list_source_chunks(self, source_id: str) -> list[dict[str, str | int]]:
        """Return ordered extracted passages for one source."""
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM sources WHERE id = ?", (source_id,)
            ).fetchone() is None:
                raise KeyError(f"Unknown source: {source_id}")
            rows = connection.execute(
                "SELECT id, position, content FROM chunks "
                "WHERE source_id = ? ORDER BY position",
                (source_id,),
            ).fetchall()
        # Rename the database column ``content`` to the API key ``text``.
        return [
            {"id": row["id"], "position": row["position"], "text": row["content"]}
            for row in rows
        ]

    def get_chunk_in_scope(
        self, chunk_id: str, space_ids: Sequence[str]
    ) -> SearchResult | None:
        """Revalidate a passage and its provenance against an explicit scope."""
        # Scope normalisation pattern used by every scoped method:
        # ``dict.fromkeys(items)`` makes a dictionary whose keys are the items;
        # dictionaries keep insertion order and cannot hold duplicate keys, so
        # this removes duplicates while preserving order. ``tuple(...)`` turns
        # the keys into an immutable tuple.
        selected_spaces = tuple(dict.fromkeys(space_ids))
        # Fail closed: an empty scope is rejected, never treated as "all".
        if not selected_spaces:
            raise ValueError("Select at least one knowledge space to inspect a passage.")
        if len(selected_spaces) > 100:
            raise ValueError("A request can include at most 100 knowledge spaces.")
        with self._connection() as connection:
            # Build ``?,?,?`` with one placeholder per selected space so the
            # IDs are still passed as parameters (never pasted into the SQL).
            # ``','.join(...)`` glues the pieces with commas; ``for _ in ...``
            # uses ``_`` as a throwaway loop variable. The f-string only
            # inserts these placeholder characters, not user data.
            # Every requested space must exist, otherwise the whole call fails.
            existing = connection.execute(
                f"SELECT id FROM spaces WHERE id IN "
                f"({','.join('?' for _ in selected_spaces)})",
                selected_spaces,
            ).fetchall()
            if len(existing) != len(selected_spaces):
                raise KeyError("One or more selected knowledge spaces do not exist.")
            # Look the chunk up through its source so the space restriction
            # is enforced in SQL: a chunk outside the selected spaces yields no
            # row. ``"...{}...".format(x)`` is an older string-templating
            # style that substitutes ``{}``; again only placeholders go in.
            # ``(chunk_id, *selected_spaces)`` builds a tuple where ``*``
            # *unpacks* the tuple's items in place (-> (chunk_id, s1, s2, ...)).
            row = connection.execute(
                """
                SELECT chunks.id AS chunk_id, sources.id AS source_id,
                       sources.space_id, sources.title, chunks.content
                FROM chunks
                JOIN sources ON sources.id = chunks.source_id
                WHERE chunks.id = ?
                  AND sources.space_id IN
                    ({})
                """.format(",".join("?" for _ in selected_spaces)),
                (chunk_id, *selected_spaces),
            ).fetchone()
        # Out-of-scope or nonexistent chunks are indistinguishable: None.
        if row is None:
            return None
        # Keyword arguments (``name=value``) make the call self-describing.
        # ``score=0.0``: this is a lookup, not a ranked search hit.
        return SearchResult(
            chunk_id=row["chunk_id"],
            source_id=row["source_id"],
            space_id=row["space_id"],
            title=row["title"],
            text=row["content"],
            score=0.0,
        )

    def delete_space(self, space_id: str) -> bool:
        """Delete a space and cascade-delete all of its sources and chunks."""
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM spaces WHERE id = ?", (space_id,))
        return cursor.rowcount > 0

    def create_conversation(
        self,
        space_id: str,
        title: str | None = None,
        conversation_id: str | None = None,
    ) -> str:
        """Create a conversation in exactly one known knowledge space."""
        if title is not None:
            title = title.strip() or None
        identifier = conversation_id or str(uuid4())
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM spaces WHERE id = ?", (space_id,)
            ).fetchone() is None:
                raise KeyError(f"Unknown knowledge space: {space_id}")
            connection.execute(
                "INSERT INTO conversations (id, space_id, title, created_at) "
                "VALUES (?, ?, ?, ?)",
                (identifier, space_id, title, self._timestamp()),
            )
        return identifier

    def list_conversations(self, space_id: str) -> list[dict[str, str | None]]:
        """List conversations for one known knowledge space."""
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM spaces WHERE id = ?", (space_id,)
            ).fetchone() is None:
                raise KeyError(f"Unknown knowledge space: {space_id}")
            rows = connection.execute(
                """
                SELECT id, space_id, title, created_at
                FROM conversations
                WHERE space_id = ?
                ORDER BY created_at, id
                """,
                (space_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, str | None] | None:
        """Return persisted conversation metadata, or None when unknown."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, space_id, title, created_at
                FROM conversations
                WHERE id = ?
                """,
                (conversation_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def add_conversation_turn(
        self,
        conversation_id: str,
        role: str,
        text: str,
        turn_id: str | None = None,
        activity: dict[str, object] | None = None,
    ) -> str:
        """Append a user or assistant turn to a conversation."""
        role = role.strip().lower()
        text = text.strip()
        if role not in {"user", "assistant"}:
            raise ValueError("Conversation role must be 'user' or 'assistant'.")
        if not text:
            raise ValueError("Conversation turn text must not be empty.")
        identifier = turn_id or str(uuid4())
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, space_id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown conversation: {conversation_id}")
            position = connection.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 "
                "FROM conversation_turns WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO conversation_turns "
                "(id, conversation_id, role, text, position, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    identifier,
                    conversation_id,
                    role,
                    text,
                    position,
                    self._timestamp(),
                ),
            )
            if activity is not None:
                connection.execute(
                    "INSERT INTO conversation_turn_activity (turn_id, data) "
                    "VALUES (?, ?)",
                    (
                        identifier,
                        json.dumps(activity, ensure_ascii=False),
                    ),
                )
        return identifier

    def list_conversation_turns(
        self,
        conversation_id: str,
    ) -> list[ConversationTurn]:
        """List a conversation's turns in original position order."""
        with self._connection() as connection:
            conversation = connection.execute(
                "SELECT space_id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                raise KeyError(f"Unknown conversation: {conversation_id}")
            rows = connection.execute(
                """
                SELECT t.id, t.conversation_id, c.space_id, t.role, t.text,
                       t.position, t.created_at, a.data AS activity
                FROM conversation_turns t
                JOIN conversations c ON c.id = t.conversation_id
                LEFT JOIN conversation_turn_activity a ON a.turn_id = t.id
                WHERE t.conversation_id = ?
                ORDER BY t.position
                """,
                (conversation_id,),
            ).fetchall()
        result: list[ConversationTurn] = []
        for row in rows:
            data = dict(row)
            activity = data.pop("activity")
            result.append(
                ConversationTurn(
                    **data,
                    activity=json.loads(activity) if activity is not None else None,
                )
            )
        return result

    def compact_conversation(
        self,
        conversation_id: str,
        summary: str,
        keep_recent: int = 5,
    ) -> ConversationSummary:
        """Persist a summary and retain a reference to the turns it covers."""
        summary = summary.strip()
        if not summary:
            raise ValueError("Conversation summary must not be empty.")
        if keep_recent < 0:
            raise ValueError("keep_recent must be non-negative.")
        with self._connection() as connection:
            conversation = connection.execute(
                "SELECT space_id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                raise KeyError(f"Unknown conversation: {conversation_id}")
            turns = connection.execute(
                """
                SELECT position FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY position
                """,
                (conversation_id,),
            ).fetchall()
            if not turns:
                raise ValueError("Cannot compact a conversation with no turns.")
            turn_start = turns[0]["position"]
            covered_count = max(0, len(turns) - keep_recent)
            turn_end = turns[covered_count - 1]["position"] if covered_count else -1
            if covered_count == 0:
                raise ValueError("keep_recent leaves no turns to compact.")
            identifier = str(uuid4())
            created_at = self._timestamp()
            connection.execute(
                "INSERT INTO conversation_summaries "
                "(id, conversation_id, text, turn_start, turn_end, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    identifier,
                    conversation_id,
                    summary,
                    turn_start,
                    turn_end,
                    created_at,
                ),
            )
        return ConversationSummary(
            identifier,
            conversation_id,
            conversation["space_id"],
            summary,
            turn_start,
            turn_end,
            created_at,
        )

    def list_conversation_summaries(
        self,
        conversation_id: str,
    ) -> list[ConversationSummary]:
        """List compaction summaries for a conversation."""
        with self._connection() as connection:
            conversation = connection.execute(
                "SELECT space_id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                raise KeyError(f"Unknown conversation: {conversation_id}")
            rows = connection.execute(
                """
                SELECT id, conversation_id, text, turn_start, turn_end, created_at
                FROM conversation_summaries
                WHERE conversation_id = ?
                ORDER BY created_at, turn_start
                """,
                (conversation_id,),
            ).fetchall()
        return [
            ConversationSummary(
                row["id"],
                row["conversation_id"],
                conversation["space_id"],
                row["text"],
                row["turn_start"],
                row["turn_end"],
                row["created_at"],
            )
            for row in rows
        ]

    def get_conversation_context(
        self,
        conversation_id: str,
        *,
        recent_turn_limit: int = 5,
    ) -> dict[str, object]:
        """Build bounded context from summaries and recent turns only."""
        if recent_turn_limit < 1 or recent_turn_limit > 100:
            raise ValueError("recent_turn_limit must be between 1 and 100.")
        conversation = self.get_conversation(conversation_id)
        if conversation is None:
            raise KeyError(f"Unknown conversation: {conversation_id}")
        summaries = self.list_conversation_summaries(conversation_id)
        turns = self.list_conversation_turns(conversation_id)
        covered_end = max(
            (summary.turn_end for summary in summaries),
            default=-1,
        )
        recent_turns = [
            turn
            for turn in turns
            if turn.position > covered_end
        ][-recent_turn_limit:]
        return {
            "conversation": conversation,
            "summaries": summaries,
            "turns": tuple(recent_turns),
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and all derived turns, summaries, and memories."""
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
        return cursor.rowcount > 0

    def add_memory(
        self,
        space_id: str,
        text: str,
        *,
        provenance_type: str = "user",
        provenance_id: str | None = None,
        source_id: str | None = None,
        turn_id: str | None = None,
        conversation_id: str | None = None,
        memory_id: str | None = None,
    ) -> str:
        """Store an explicit, scoped memory with validated provenance."""
        text = text.strip()
        provenance_type = provenance_type.strip().lower()
        if not text:
            raise ValueError("Memory text must not be empty.")
        if provenance_type not in {"user", "turn", "source", "summary"}:
            raise ValueError("Unsupported memory provenance type.")
        identifier = memory_id or str(uuid4())
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM spaces WHERE id = ?", (space_id,)
            ).fetchone() is None:
                raise KeyError(f"Unknown knowledge space: {space_id}")
            if source_id is not None:
                row = connection.execute(
                    "SELECT space_id FROM sources WHERE id = ?", (source_id,)
                ).fetchone()
                if row is None or row["space_id"] != space_id:
                    raise KeyError("Memory source provenance is unknown or out of scope.")
                if provenance_type != "source":
                    raise ValueError("Source provenance requires provenance_type='source'.")
            if turn_id is not None:
                row = connection.execute(
                    """
                    SELECT c.space_id
                    FROM conversation_turns t
                    JOIN conversations c ON c.id = t.conversation_id
                    WHERE t.id = ?
                    """,
                    (turn_id,),
                ).fetchone()
                if row is None or row["space_id"] != space_id:
                    raise KeyError("Memory turn provenance is unknown or out of scope.")
            if conversation_id is not None:
                row = connection.execute(
                    "SELECT space_id FROM conversations WHERE id = ?",
                    (conversation_id,),
                ).fetchone()
                if row is None or row["space_id"] != space_id:
                    raise KeyError("Memory conversation is unknown or out of scope.")
            connection.execute(
                "INSERT INTO memories "
                "(id, space_id, text, provenance_type, provenance_id, source_id, "
                "turn_id, conversation_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    identifier,
                    space_id,
                    text,
                    provenance_type,
                    provenance_id,
                    source_id,
                    turn_id,
                    conversation_id,
                    self._timestamp(),
                ),
            )
        return identifier

    def list_memories(self, space_id: str) -> list[MemoryRecord]:
        """List user-confirmed memory records for one known space."""
        with self._connection() as connection:
            if connection.execute(
                "SELECT 1 FROM spaces WHERE id = ?", (space_id,)
            ).fetchone() is None:
                raise KeyError(f"Unknown knowledge space: {space_id}")
            rows = connection.execute(
                """
                SELECT id, space_id, text, provenance_type, provenance_id, created_at
                FROM memories
                WHERE space_id = ?
                ORDER BY created_at, id
                """,
                (space_id,),
            ).fetchall()
        return [MemoryRecord(**dict(row)) for row in rows]

    def search_memories(
        self,
        query: str,
        space_ids: Sequence[str],
        limit: int = 5,
    ) -> list[MemoryRecord]:
        """Search memories only within explicitly selected known spaces."""
        selected_spaces = tuple(dict.fromkeys(space_ids))
        if not selected_spaces:
            raise ValueError("Select at least one knowledge space to search.")
        if len(selected_spaces) > 100:
            raise ValueError("A search can include at most 100 knowledge spaces.")
        if not 1 <= limit <= _MAX_RESULTS:
            raise ValueError(f"Search limit must be between 1 and {_MAX_RESULTS}.")
        terms = re.findall(r"[^\W_]+", query, flags=re.UNICODE)
        if not terms:
            return []
        match_query = " OR ".join(f'"{term}"' for term in terms)
        with self._connection() as connection:
            existing_spaces = connection.execute(
                f"SELECT id FROM spaces WHERE id IN "
                f"({','.join('?' for _ in selected_spaces)})",
                selected_spaces,
            ).fetchall()
            if len(existing_spaces) != len(selected_spaces):
                raise KeyError("One or more selected knowledge spaces do not exist.")
            rows = connection.execute(
                f"""
                SELECT memory_search.memory_id AS id,
                       memory_search.space_id,
                       memory_search.text,
                       memories.provenance_type,
                       memories.provenance_id,
                       memories.created_at
                FROM memory_search
                JOIN memories ON memories.id = memory_search.memory_id
                WHERE memory_search MATCH ?
                  AND memory_search.space_id IN
                    ({','.join('?' for _ in selected_spaces)})
                ORDER BY bm25(memory_search), memories.id
                LIMIT ?
                """,
                (match_query, *selected_spaces, limit),
            ).fetchall()
        return [MemoryRecord(**dict(row)) for row in rows]

    def delete_memory(self, memory_id: str) -> bool:
        """Delete one inspectable memory record."""
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE id = ?",
                (memory_id,),
            )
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
