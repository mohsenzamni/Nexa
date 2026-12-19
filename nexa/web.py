"""Loopback-only local HTTP API and static interface for Nexa.

This module is the web boundary of the application. It exposes a small JSON
API (under ``/api/...``) and serves the browser UI files from ``nexa/static``.
All real work (storage, retrieval, the AI agent) is delegated to other modules;
this file only validates requests, routes them, and formats responses.

Security invariants enforced here:

* The server only binds to a loopback address (127.0.0.1 / ::1), so it is not
  reachable from other machines.
* Requests that change state (POST/PATCH/DELETE) must come from a loopback
  ``Host`` and, if an ``Origin`` header is present, from the same loopback
  origin. This blocks other websites from driving the local API (CSRF and DNS
  rebinding style attacks).
* Request bodies, uploads, and individual fields have explicit size limits.
* Knowledge spaces are always named explicitly in the URL; nothing falls back
  to "all spaces".
* Errors returned to the browser never include internal details for
  unexpected failures, and logs contain categories only, never user content.
"""

# See nexa/__main__.py for what this "from __future__" line does: it only
# changes how type hints are stored, not how the program behaves.
from __future__ import annotations

# Standard-library imports. "import x" brings in module x; "from x import y"
# brings in just the name y.
import base64      # decode file uploads that the browser sends as base64 text
import binascii    # the error type raised by base64 for malformed input
import ipaddress   # parse IP addresses so we can check "is this loopback?"
import json        # convert between JSON text and Python dicts/lists
import logging     # diagnostic logging (categories only, no user content)
import mimetypes   # guess a Content-Type from a file name (e.g. .css)
from pathlib import Path
import re
import sqlite3     # imported to catch database errors by type
import tempfile    # create a short-lived temporary file for uploads
import time        # measure how long a request takes
from threading import Thread
# BaseHTTPRequestHandler handles one HTTP request; ThreadingHTTPServer accepts
# connections and runs each request in its own thread.
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
# ``Any`` is a type hint meaning "any type is acceptable".
from typing import Any
from urllib.parse import unquote, urlsplit

# Relative imports (leading dot = the ``nexa`` package itself).
from .agent import AgentService
from .ingestion import DEFAULT_MAX_TEXT_BYTES, ingest_file, ingest_text, ingest_url
from .providers import ProviderConfig, ProviderError, create_provider
from .storage import KnowledgeStore


# Module-level "constants". Python has no real constants; the ALL_CAPS name is a
# convention meaning "do not change", and the leading underscore means
# "private to this module".
# Largest accepted HTTP request body: 36 MiB (36 * 1024 * 1024 bytes). It is
# larger than the upload limit because base64 inflates data by about one third.
_MAX_REQUEST_BYTES = 36 * 1024 * 1024
# Largest accepted uploaded file after decoding: 25 MiB.
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# Maximum length of the base64 text for a 25 MiB file: base64 turns every 3
# bytes into 4 characters; ``//`` is integer (floor) division.
_MAX_UPLOAD_BASE64_CHARS = 4 * ((_MAX_UPLOAD_BYTES + 2) // 3)
# Folder holding the browser UI. ``__file__`` is this file's path; ``.resolve()``
# makes it absolute; ``.parent`` is its folder; ``/ "static"`` joins a subfolder.
_STATIC_DIR = Path(__file__).resolve().parent / "static"
# A logger named after this module ("nexa.web"). ``__name__`` is the module's
# dotted name, set automatically by Python.
_LOGGER = logging.getLogger(__name__)


# "class X(Y):" defines a class X that *inherits* from Y, meaning it gets all of
# Y's behavior and can override parts of it. A class is a blueprint for objects
# that bundle data (attributes) with functions (methods).
class NexaHTTPServer(ThreadingHTTPServer):
    """HTTP server that owns the shared application objects.

    It inherits the socket handling and per-request threading from
    ``ThreadingHTTPServer`` and adds the storage, agent, and provider
    configuration that every request handler reads via ``self.server``.
    """

    # Class attributes: settings shared by all instances that override defaults
    # of the parent class. Daemon threads do not block the process from exiting;
    # allow_reuse_address lets the server restart quickly on the same port.
    daemon_threads = True
    allow_reuse_address = True

    # ``__init__`` is the constructor, run when ``NexaHTTPServer(...)`` is
    # called. ``self`` is the object being created (like ``this`` in other
    # languages); it is always the first parameter of a method and is passed
    # automatically. ``address: tuple[str, int]`` is a type hint: a (host, port)
    # pair. ``-> None`` means it returns nothing.
    def __init__(
        self,
        address: tuple[str, int],
        store: KnowledgeStore,
        agent: AgentService,
        config: ProviderConfig,
    ) -> None:
        # Store the dependencies as attributes on the server so handlers can
        # reach them through ``self.server``.
        self.store = store
        self.agent = agent
        self.provider_config = config
        # ``super().__init__`` calls the parent class's constructor. The second
        # argument is the handler class used to process every request.
        super().__init__(address, NexaRequestHandler)


class NexaRequestHandler(BaseHTTPRequestHandler):
    """Handles one HTTP request: validates it, routes it, and sends JSON.

    A new instance is created for every incoming request. The base class parses
    the request line and headers and then calls the ``do_<METHOD>`` method that
    matches the HTTP verb (``do_GET`` for GET, and so on).

    Routes (all JSON unless noted; ``{id}`` values come from the URL path):

    * ``GET    /``, ``/app.js``, ``/style.css``  static browser UI files
    * ``GET    /api/config``                     provider name/model/consent flag
    * ``GET    /api/spaces``                     list knowledge spaces
    * ``GET    /api/spaces/{id}/sources``        list sources in a space
    * ``GET    /api/spaces/{id}/conversations``  list conversations in a space
    * ``GET    /api/spaces/{id}/memories``       list saved memories in a space
    * ``GET    /api/sources/{id}``               one source and its passages
    * ``GET    /api/conversations/{id}``         conversation, turns, summaries
    * ``POST   /api/spaces``                     create a space
    * ``POST   /api/spaces/{id}/sources``        add a text, URL, or file source
    * ``POST   /api/spaces/{id}/conversations``  start a conversation
    * ``POST   /api/spaces/{id}/memories``       save a memory (explicit action)
    * ``POST   /api/conversations/{id}/messages`` ask the agent a question
    * ``PATCH  /api/spaces/{id}``                rename a space
    * ``DELETE /api/spaces/{id}``, ``/api/sources/{id}``,
      ``/api/conversations/{id}``, ``/api/memories/{id}`` delete an item
    """

    # A class-level type hint (no value assigned): the inherited ``server``
    # attribute is really our NexaHTTPServer, which lets editors and type
    # checkers know it has ``store``, ``agent`` and ``provider_config``.
    server: NexaHTTPServer
    # Use HTTP/1.1 so connections can stay open (keep-alive). Every response
    # therefore must send an accurate Content-Length header.
    protocol_version = "HTTP/1.1"

    # ``*args`` collects any extra positional arguments into a tuple. This
    # overrides the base class method, which prints one line per request to the
    # console. Doing nothing (``return``) silences it, so request lines (which
    # could contain sensitive paths) are not printed; our own logger records
    # non-sensitive categories instead.
    def log_message(self, format: str, *args: object) -> None:
        return

    # The base class calls these methods by name, depending on the HTTP verb.
    # Each hands a route-handling method to ``_dispatch``, which adds the shared
    # validation and error handling. Passing ``self._get`` (without
    # parentheses) passes the method itself as a value rather than calling it.
    def do_GET(self) -> None:
        self._dispatch(self._get)

    # ``state_changing=True`` is a keyword argument: requests that modify data
    # get the extra origin check in ``_dispatch``.
    def do_POST(self) -> None:
        self._dispatch(self._post, state_changing=True)

    def do_PATCH(self) -> None:
        self._dispatch(self._patch, state_changing=True)

    def do_DELETE(self) -> None:
        self._dispatch(self._delete, state_changing=True)

    # The bare ``*`` in the parameter list means every parameter after it must
    # be passed by name (``state_changing=...``), never positionally.
    def _dispatch(self, operation: Any, *, state_changing: bool = False) -> None:
        """Run a route method with origin checks, logging, and error mapping.

        Exceptions raised by route code are translated into HTTP status codes
        here, so route methods can simply ``raise``. Messages for expected
        client errors are returned; unexpected local failures return a generic
        message so internals are not leaked.
        """
        # monotonic() is a clock that never goes backwards, ideal for timing.
        started = time.monotonic()
        # Remember the status code sent (filled in by ``send_response`` below).
        self._response_status = None
        # Only the route method's name is logged, never the URL or body.
        _LOGGER.info("Request started; operation=%s", operation.__name__)
        # try/except/finally: run the "try" body; if an exception is raised,
        # the first matching "except" clause handles it; "finally" always runs.
        try:
            # Security: reject cross-site/foreign-host state changes before
            # touching any data.
            if state_changing:
                self._validate_origin()
            # Call the route method that was passed in.
            operation()
        # Exception classes are checked top to bottom. ``as error`` names the
        # caught exception object. 403 = Forbidden.
        except PermissionError as error:
            _LOGGER.warning("Request rejected; category=permission")
            self._send_json(403, {"error": str(error)})
        # KeyError is raised by lookups for unknown ids. ``str(error)`` of a
        # KeyError wraps the text in quotes, so ``.strip("'")`` removes them.
        # 404 = Not Found.
        except KeyError as error:
            _LOGGER.warning("Request rejected; category=not_found")
            self._send_json(404, {"error": str(error).strip("'")})
        except FileNotFoundError as error:
            _LOGGER.warning("Request rejected; category=not_found")
            self._send_json(404, {"error": str(error)})
        # ValueError is used throughout for invalid client input (bad JSON,
        # too long, unknown scope...). 400 = Bad Request.
        except ValueError as error:
            _LOGGER.warning("Request rejected; category=invalid_input")
            self._send_json(400, {"error": str(error)})
        # The configured AI provider failed. 502 = Bad Gateway (upstream error).
        except ProviderError as error:
            _LOGGER.warning("Request failed; category=provider")
            self._send_json(502, {"error": str(error)})
        # Local failures (database, file system, programming errors): return a
        # fixed generic message with 500 so internal details are not exposed,
        # and log only the exception's type name, never its message.
        except (sqlite3.Error, OSError, TypeError, RuntimeError) as error:
            _LOGGER.error("Request failed; category=local error_type=%s", type(error).__name__)
            self._send_json(500, {"error": "The local request failed."})
        # Anything else is unexpected: log it, then bare ``raise`` re-throws the
        # same exception so it is not silently swallowed.
        except Exception as error:
            _LOGGER.error("Request failed; category=unexpected error_type=%s", type(error).__name__)
            raise
        # Runs whether or not an exception happened: record the outcome. The
        # ``%d`` placeholder formats an integer; elapsed time is in milliseconds.
        finally:
            _LOGGER.info(
                "Request finished; operation=%s status=%s elapsed_ms=%d",
                operation.__name__, self._response_status,
                int((time.monotonic() - started) * 1000),
            )

    # Overrides the parent's method (same name) to remember the status code for
    # logging, then calls the original implementation through ``super()``.
    def send_response(self, code: int, message: str | None = None) -> None:
        self._response_status = code
        _LOGGER.info("Response started; status=%d", code)
        super().send_response(code, message)

    def _validate_origin(self) -> None:
        """Reject state-changing requests that did not come from this app.

        Browsers let any web page send requests to ``localhost``. Without this
        check a malicious site could make your browser modify your local data
        (CSRF), or use DNS rebinding to make a hostile domain resolve to
        127.0.0.1. Checking ``Host`` and ``Origin`` defeats both.
        """
        # Browsers label each request with Sec-Fetch-Site; "cross-site" means
        # it was triggered by a different website. ``.get(name, default)``
        # returns the default if the header is missing.
        fetch_site = self.headers.get("Sec-Fetch-Site", "").lower()
        if fetch_site == "cross-site":
            raise PermissionError("Cross-site state changes are not allowed.")
        host = self.headers.get("Host", "")
        # Tuple unpacking: the function returns two values that are assigned to
        # two names at once. It raises PermissionError for non-loopback hosts.
        host_name, host_port = _parse_loopback_authority(host)
        if host_port != self.server.server_port:
            raise PermissionError("Request host does not match the local server.")
        origin = self.headers.get("Origin")
        # Requests without an Origin header (e.g. command-line tools) already
        # passed the Host check, so they are allowed.
        if origin is None:
            return
        try:
            parts = urlsplit(origin)
            # ``a or b`` yields b when a is empty/None/0: use the explicit port,
            # else the scheme's default (443 for https, 80 otherwise).
            origin_port = parts.port or (443 if parts.scheme == "https" else 80)
            origin_host = (parts.hostname or "").lower()
        except ValueError:
            # ``from None`` hides the original exception from the error chain.
            raise PermissionError("Request origin is not allowed.") from None
        # The origin must be plain http, match the Host header's name, use our
        # port, and be one of the loopback names.
        if (
            parts.scheme != "http"
            or origin_host != host_name
            or origin_port != self.server.server_port
            or origin_host not in {"localhost", "127.0.0.1", "::1"}
        ):
            raise PermissionError("Request origin is not allowed.")

    def _get(self) -> None:
        """Route and answer GET (read-only) requests."""
        # ``self.path`` is the raw request target, e.g. "/api/spaces?x=1";
        # ``urlsplit(...).path`` drops any query string.
        path = urlsplit(self.path).path
        # Static UI files. ``return f(...)`` is used as a shortcut for "call f,
        # then stop"; the value is None. ``path[1:]`` slices off the leading "/".
        if path == "/":
            return self._send_static("index.html")
        # ``{a, b}`` is a set literal; ``in`` tests membership.
        if path in {"/app.js", "/style.css"}:
            return self._send_static(path[1:])
        parts = _path_parts(path)
        # GET /api/config: tells the UI which provider is configured and
        # whether the user must give consent before data is sent to it.
        if parts == ["api", "config"]:
            return self._send_json(
                200,
                {
                    "provider": self.server.provider_config.provider,
                    "model": self.server.provider_config.model,
                    "requires_consent": self.server.agent.provider.requires_consent,
                },
            )
        # GET /api/spaces: list every knowledge space.
        if parts == ["api", "spaces"]:
            return self._send_json(200, {"spaces": self.server.store.list_spaces()})
        # GET /api/spaces/{space_id}/{sources|conversations|memories}. The space
        # id is always explicit in the URL, so listings are scoped to one space.
        # ``parts[:2]`` is a slice: the first two items of the list.
        if len(parts) == 4 and parts[:2] == ["api", "spaces"]:
            space_id, resource = parts[2], parts[3]
            if resource == "sources":
                return self._send_json(
                    200,
                    {"sources": self.server.store.list_sources(space_id)},
                )
            if resource == "conversations":
                return self._send_json(
                    200,
                    {
                        "conversations": self.server.store.list_conversations(space_id)
                    },
                )
            if resource == "memories":
                return self._send_json(
                    200,
                    {
                        # A list comprehension: builds a new list by applying
                        # ``_memory_dict`` to every memory in the space.
                        "memories": [
                            _memory_dict(item)
                            for item in self.server.store.list_memories(space_id)
                        ]
                    },
                )
        # GET /api/sources/{source_id}: one source with all of its passages.
        if len(parts) == 3 and parts[:2] == ["api", "sources"]:
            source = self.server.store.get_source(parts[2])
            if source is None:
                return self._send_json(404, {"error": "Unknown source."})
            return self._send_json(
                200,
                {
                    "source": source,
                    "passages": self.server.store.list_source_chunks(parts[2]),
                },
            )
        # GET /api/conversations/{conversation_id}: the conversation, its turns
        # (with citations re-validated against the store), and summaries.
        if len(parts) == 3 and parts[:2] == ["api", "conversations"]:
            conversation_id = parts[2]
            conversation = self.server.store.get_conversation(conversation_id)
            if conversation is None:
                return self._send_json(404, {"error": "Unknown conversation."})
            return self._send_json(
                200,
                {
                    "conversation": conversation,
                    "turns": self._conversation_turns(conversation),
                    # Summaries are kept separate from source evidence.
                    "summaries": [
                        {
                            "id": item.id,
                            "text": item.text,
                            "turn_start": item.turn_start,
                            "turn_end": item.turn_end,
                        }
                        for item in self.server.store.list_conversation_summaries(
                            conversation_id
                        )
                    ],
                },
            )
        # Nothing matched.
        self._send_json(404, {"error": "Route not found."})

    def _post(self) -> None:
        """Route and answer POST (create / ask) requests; body must be JSON."""
        parts = _path_parts(urlsplit(self.path).path)
        # Parse and size-check the JSON body before routing (see _read_json).
        body = self._read_json()
        # POST /api/spaces: create a knowledge space from {"name": "..."}.
        if parts == ["api", "spaces"]:
            name = _required_string(body, "name", limit=200)
            space_id = self.server.store.create_space(name)
            return self._send_json(
                201,
                # ``next(generator)`` returns the first matching item: the
                # newly created space, found by id in the list of spaces.
                {"space": next(
                    item
                    for item in self.server.store.list_spaces()
                    if item["id"] == space_id
                )},
            )
        # POST /api/spaces/{space_id}/{sources|conversations|memories}
        if len(parts) == 4 and parts[:2] == ["api", "spaces"]:
            space_id, action = parts[2], parts[3]
            # Add pasted text as a source. ``body.get(key)`` returns None when
            # the key is absent instead of raising an error.
            if action == "sources" and body.get("kind") == "text":
                title = _required_string(body, "title", limit=500)
                text = _required_string(body, "text", limit=DEFAULT_MAX_TEXT_BYTES)
                _LOGGER.info("Ingestion started; kind=text")
                result = ingest_text(
                    self.server.store, space_id, title, text, source_type="text"
                )
                _LOGGER.info("Ingestion finished; kind=text chunks=%d", result.chunk_count)
                return self._send_json(201, {"ingestion": _ingestion_dict(result)})
            # Add a public web page. The ingestion module applies its own
            # network safeguards (it refuses private/internal destinations).
            if action == "sources" and body.get("kind") == "url":
                url = _required_string(body, "url", limit=4000)
                _LOGGER.info("Ingestion started; kind=url")
                result = ingest_url(self.server.store, space_id, url)
                _LOGGER.info("Ingestion finished; kind=url chunks=%d", result.chunk_count)
                return self._send_json(201, {"ingestion": _ingestion_dict(result)})
            # Add an uploaded file (sent base64-encoded inside the JSON).
            if action == "sources" and body.get("kind") == "file":
                _LOGGER.info("Ingestion started; kind=file")
                return self._ingest_upload(space_id, body)
            # Start a new, empty conversation inside this space. The title is
            # optional but, when present, must be a string.
            if action == "conversations":
                title = body.get("title")
                if title is not None and not isinstance(title, str):
                    raise ValueError("Conversation title must be a string.")
                conversation_id = self.server.store.create_conversation(
                    space_id, title
                )
                return self._send_json(
                    201,
                    {
                        "conversation": self.server.store.get_conversation(
                            conversation_id
                        )
                    },
                )
            # Save a memory note. Memory is only ever written by this explicit
            # user action (provenance "user"), never automatically.
            if action == "memories":
                text = _required_string(body, "text", limit=10_000)
                memory_id = self.server.store.add_memory(
                    space_id, text, provenance_type="user"
                )
                memory = next(
                    item
                    for item in self.server.store.list_memories(space_id)
                    if item.id == memory_id
                )
                return self._send_json(201, {"memory": _memory_dict(memory)})
        # POST /api/conversations/{conversation_id}/messages: ask a question.
        if len(parts) == 4 and parts[:2] == ["api", "conversations"] and parts[3] == "messages":
            conversation_id = parts[2]
            question = _required_string(body, "question", limit=20_000)
            # Consent defaults to False when omitted; it must be a real JSON
            # boolean (not the string "true") to avoid accidental consent.
            consent = body.get("provider_consent", False)
            if not isinstance(consent, bool):
                raise ValueError("provider_consent must be a boolean.")
            answer_mode = body.get("answer_mode", "legacy")
            if answer_mode not in ("legacy", "library", "hybrid"):
                raise ValueError("answer_mode must be 'library' or 'hybrid'.")
            # Privacy invariant: with an external provider, refuse to send
            # anything unless the user explicitly consented in this request.
            if self.server.agent.provider.requires_consent and not consent:
                raise PermissionError(
                    "Before sending, consent is required to share the question, "
                    "recent conversation context, and any retrieved passages with "
                    "the configured external provider."
                )
            user_turn_id = self.server.store.add_conversation_turn(
                conversation_id, "user", question
            )
            # The agent runs a bounded, read-only tool loop restricted to the
            # conversation's own knowledge space (enforced in the agent).
            answer = self.server.agent.answer(
                conversation_id, question, provider_consent=consent, answer_mode=answer_mode
            )
            # Persist the reply together with an "activity" record of what the
            # agent actually did. Only citation ids are stored (the text is
            # re-read from storage when displayed) so deleted sources vanish.
            assistant_turn_id = self.server.store.add_conversation_turn(
                conversation_id,
                "assistant",
                answer.text,
                activity={
                    "grounded": answer.grounded,
                    "answer_mode": answer_mode,
                    "citations": [
                        {"chunk_id": item.chunk_id} for item in answer.citations
                    ],
                    "tool_executions": [
                        {
                            "tool": item.tool,
                            "arguments": item.arguments,
                            "result_count": item.result_count,
                            "result_ids": list(item.result_ids),
                        }
                        for item in answer.tool_executions
                    ],
                    "errors": list(answer.errors),
                },
            )
            # Respond with the answer, citation details (validated against
            # passages retrieved for this request), and the tool-execution log.
            return self._send_json(
                200,
                {
                    "user_turn_id": user_turn_id,
                    "assistant_turn_id": assistant_turn_id,
                    "answer": answer.text,
                    "grounded": answer.grounded,
                    "answer_mode": answer_mode,
                    "citations": [
                        {
                            "chunk_id": item.chunk_id,
                            "source_id": item.source_id,
                            "space_id": item.space_id,
                            "title": item.title,
                            "text": item.text,
                        }
                        for item in answer.citations
                    ],
                    "tool_executions": [
                        {
                            "tool": item.tool,
                            "arguments": item.arguments,
                            "result_count": item.result_count,
                            "result_ids": item.result_ids,
                        }
                        for item in answer.tool_executions
                    ],
                    "agent_errors": answer.errors,
                },
            )
        self._send_json(404, {"error": "Route not found."})

    def _patch(self) -> None:
        """Route PATCH requests; only renaming a space is supported."""
        parts = _path_parts(urlsplit(self.path).path)
        # Only /api/spaces/{space_id} is valid. ``!=`` means "not equal".
        if len(parts) != 3 or parts[:2] != ["api", "spaces"]:
            return self._send_json(404, {"error": "Route not found."})
        body = self._read_json()
        # ``rename_space`` returns False when the id does not exist.
        if not self.server.store.rename_space(
            parts[2], _required_string(body, "name", limit=200)
        ):
            return self._send_json(404, {"error": "Unknown knowledge space."})
        self._send_json(
            200,
            {
                "space": next(
                    item
                    for item in self.server.store.list_spaces()
                    if item["id"] == parts[2]
                )
            },
        )

    def _conversation_turns(
        self, conversation: dict[str, str | None]
    ) -> list[dict[str, object]]:
        """Return a conversation's turns with citations re-checked for display.

        Turns store only citation ids. Here each id is looked up again, limited
        to the conversation's own space, so a passage whose source was deleted
        (or that belongs to another space) is never shown. The number of
        dropped citations is reported as ``deleted_citation_count``.
        """
        turns = self.server.store.list_conversation_turns(str(conversation["id"]))
        # Explicit scope: only this conversation's space is allowed.
        space_ids = [str(conversation["space_id"])]
        rendered: list[dict[str, object]] = []
        for turn in turns:
            data = _turn_dict(turn)
            activity = turn.activity
            if activity and isinstance(activity.get("citations"), list):
                requested_citations = activity["citations"]
                citations = []
                for citation in requested_citations:
                    # Stored data is treated as untrusted: skip malformed
                    # entries rather than trusting their shape.
                    if not isinstance(citation, dict):
                        continue
                    chunk_id = citation.get("chunk_id")
                    if not isinstance(chunk_id, str):
                        continue
                    passage = self.server.store.get_chunk_in_scope(
                        chunk_id, space_ids
                    )
                    if passage is not None:
                        citations.append(
                            {
                                "chunk_id": passage.chunk_id,
                                "source_id": passage.source_id,
                                "space_id": passage.space_id,
                                "title": passage.title,
                                "text": passage.text,
                            }
                        )
                # ``{**activity, "citations": ...}`` copies every key of
                # ``activity`` ("dict unpacking") and then overrides some.
                data["activity"] = {
                    **activity,
                    "citations": citations,
                    "deleted_citation_count": len(requested_citations) - len(citations),
                }
            rendered.append(data)
        return rendered

    def _delete(self) -> None:
        """Route DELETE requests for spaces, sources, conversations, memories."""
        parts = _path_parts(urlsplit(self.path).path)
        if len(parts) == 3 and parts[:2] == ["api", "spaces"]:
            deleted = self.server.store.delete_space(parts[2])
        elif len(parts) == 3 and parts[:2] == ["api", "sources"]:
            deleted = self.server.store.delete_source(parts[2])
        elif len(parts) == 3 and parts[:2] == ["api", "conversations"]:
            deleted = self.server.store.delete_conversation(parts[2])
        elif len(parts) == 3 and parts[:2] == ["api", "memories"]:
            # Memories are deleted only within an explicitly selected space,
            # named by the X-Nexa-Space header. A memory id from another space
            # (or no header at all) is reported as unknown, never deleted.
            space_id = self.headers.get("X-Nexa-Space", "")
            # A set comprehension (braces, no "key: value"): the set of ids of
            # all memories in the selected space.
            memory_ids = {
                item.id for item in self.server.store.list_memories(space_id)
            }
            if parts[2] not in memory_ids:
                return self._send_json(404, {"error": "Unknown memory in selected space."})
            deleted = self.server.store.delete_memory(parts[2])
        else:
            return self._send_json(404, {"error": "Route not found."})
        if not deleted:
            return self._send_json(404, {"error": "Item not found."})
        self._send_json(200, {"deleted": True})

    def _ingest_upload(self, space_id: str, body: dict[str, Any]) -> None:
        """Validate and ingest a base64-encoded uploaded file into a space.

        The upload is size-limited, restricted to an allowlist of file types,
        written to a temporary file for the ingestion code, and the temporary
        file is always deleted afterwards.
        """
        filename = _required_string(body, "filename", limit=255)
        encoded = _required_string(
            body, "content_base64", limit=_MAX_UPLOAD_BASE64_CHARS
        )
        try:
            # ``validate=True`` rejects any characters outside the base64
            # alphabet instead of silently ignoring them.
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("Uploaded file data is not valid base64.") from None
        if not data:
            raise ValueError("Uploaded file must not be empty.")
        # Re-check the decoded size; the base64 text limit is only approximate.
        if len(data) > _MAX_UPLOAD_BYTES:
            raise ValueError("Uploaded file exceeds the 25 MB limit.")
        # Decide the type from the extension only (allowlist), lower-cased.
        suffix = Path(filename).suffix.lower()
        if suffix not in {".txt", ".md", ".markdown", ".pdf"}:
            raise ValueError(
                "Unsupported file type. Nexa supports .txt, Markdown, and text-based PDF."
            )
        # ``Path | None`` is a type hint meaning "a Path or None".
        temporary_path: Path | None = None
        try:
            # A "context manager": ``with ... as file:`` guarantees the file is
            # closed when the block ends, even if an error occurs. ``delete=False``
            # keeps the file on disk after closing so ingest_file can read it;
            # it is removed manually in ``finally`` below.
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=suffix, prefix="nexa-upload-", delete=False
            ) as file:
                file.write(data)
                temporary_path = Path(file.name)
            # Only the bare file name (``.name`` strips any directory parts, so
            # "../../x.txt" becomes "x.txt") is used as the title/location.
            result = ingest_file(
                self.server.store,
                space_id,
                temporary_path,
                title=Path(filename).name,
                source_location=Path(filename).name,
                max_bytes=_MAX_UPLOAD_BYTES,
            )
        finally:
            # Always clean up the temporary copy; missing_ok avoids an error if
            # it is already gone.
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        _LOGGER.info("Ingestion finished; kind=file chunks=%d", result.chunk_count)
        self._send_json(201, {"ingestion": _ingestion_dict(result)})

    def _read_json(self) -> dict[str, Any]:
        """Read and validate the request body as a JSON object (a dict).

        Enforces a present, sane Content-Length, a maximum body size, a JSON
        Content-Type, valid JSON, and a top-level object. The size is checked
        from the header *before* reading, so oversized bodies are not buffered.
        """
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("Content-Length is invalid.") from None
        if length < 1:
            raise ValueError("Request body must be a JSON object.")
        if length > _MAX_REQUEST_BYTES:
            raise ValueError("Request body exceeds the 36 MB limit.")
        # Content-Type may carry parameters ("application/json; charset=utf-8");
        # ``split(";", 1)[0]`` keeps only the media type before the first ";".
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise ValueError("Content-Type must be application/json.")
        try:
            # ``self.rfile`` is the incoming byte stream; read exactly
            # ``length`` bytes and parse them as JSON.
            body = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("Request body must contain valid JSON.") from None
        # JSON can also be a list, number, etc.; only an object is accepted.
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object.")
        return body

    def _send_static(self, filename: str) -> None:
        """Send one file from the static UI folder (only known names reach it)."""
        # ``resolve()`` follows ".." and symlinks to an absolute path. The
        # check below ensures the file sits directly inside the static folder
        # (path-traversal protection) and really exists.
        path = (_STATIC_DIR / filename).resolve()
        if path.parent != _STATIC_DIR.resolve() or not path.is_file():
            return self._send_json(404, {"error": "Not found."})
        content = path.read_bytes()
        # ``a or b``: fall back to a generic binary type when unknown.
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self._security_headers()
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, status: int, payload: object) -> None:
        """Serialize ``payload`` to JSON and send it with the given status."""
        # ``ensure_ascii=False`` keeps non-English characters readable; the
        # text is then encoded to bytes, which is what sockets transmit.
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._security_headers()
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _security_headers(self) -> None:
        """Add browser-hardening headers to every response."""
        # Stop browsers from guessing (sniffing) content types.
        self.send_header("X-Content-Type-Options", "nosniff")
        # Never leak the page URL to other sites via the Referer header.
        self.send_header("Referrer-Policy", "no-referrer")
        # Content Security Policy: the page may only load scripts, styles,
        # images, and network connections from this same server (no inline
        # scripts, no plugins, no framing by other sites). Adjacent string
        # literals are joined into one string by Python.
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; connect-src 'self'; img-src 'self' data:; "
            "style-src 'self'; script-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'",
        )
        # Responses may contain private data; do not let browsers cache them.
        self.send_header("Cache-Control", "no-store")


# ``*`` in the parameter list makes all parameters keyword-only. ``str | Path |
# None`` means "text, a Path, or None"; ``= None`` supplies a default value.
def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    database_path: str | Path | None = None,
    config: ProviderConfig | None = None,
    store: KnowledgeStore | None = None,
    agent: AgentService | None = None,
) -> NexaHTTPServer:
    """Build (but do not start) the local server.

    Everything except ``host`` and ``port`` is optional: missing pieces are
    created from defaults (environment configuration, a SQLite file under
    ``~/.nexa``, and an agent for the configured provider). Tests can inject
    fakes through ``store``, ``agent`` and ``config``. Raises ``ValueError``
    for an invalid port or any non-loopback host (security invariant).
    """
    if not 0 <= port <= 65535:
        raise ValueError("Server port must be between 0 and 65535.")
    # Security invariant: refuse to listen on anything but loopback. Parsing the
    # host as an IP address also rejects host names (which could resolve to a
    # public interface). ``ip_address`` itself raises ValueError for non-IPs;
    # both failure paths below end with the same error message.
    try:
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError("Nexa must bind to a loopback address.")
    except ValueError as error:
        if str(error) == "Nexa must bind to a loopback address.":
            raise
        raise ValueError("Nexa must bind to a loopback address.") from error
    # ``x or y`` uses y when x is None/empty: use the supplied object, else
    # build a default one.
    actual_config = config or ProviderConfig.from_env()
    actual_store = store or KnowledgeStore(
        database_path
        or Path.home() / ".nexa" / "nexa.sqlite3"
    )
    actual_agent = agent or AgentService(
        actual_store,
        create_provider(actual_config),
        context_budget=actual_config.context_budget,
    )
    return NexaHTTPServer((host, port), actual_store, actual_agent, actual_config)


def _parse_loopback_authority(value: str) -> tuple[str, int]:
    """Parse a ``Host`` header ("host:port") and require a loopback host.

    Returns ``(lower-cased host name, port)``; the port defaults to 80 when
    absent. Raises ``PermissionError`` for any non-loopback host, which blocks
    DNS-rebinding requests that carry an attacker-controlled host name.
    """
    try:
        # The "//" prefix makes urlsplit treat the text as host[:port].
        parsed = urlsplit("//" + value)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        raise PermissionError("Request host is not allowed.") from None
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise PermissionError("Request host is not allowed.")
    return host, port or 80


def _path_parts(path: str) -> list[str]:
    """Split a URL path into its non-empty, percent-decoded segments.

    "/api/spaces/ab%20c/" becomes ["api", "spaces", "ab c"]. Routing compares
    these lists, so there is no pattern matching on raw text.
    """
    # List comprehension with a filter: "for part in ... if part" keeps only
    # non-empty segments; ``unquote`` decodes %XX escape sequences.
    return [unquote(part) for part in path.split("/") if part]


def _required_string(
    body: dict[str, Any], key: str, *, limit: int
) -> str:
    """Return ``body[key]`` stripped, requiring a non-blank string <= ``limit``.

    Raises ``ValueError`` (reported to the client as HTTP 400) otherwise. The
    length limit is checked on the original text before stripping.
    """
    value = body.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string.")
    if len(value) > limit:
        raise ValueError(f"{key} exceeds the {limit}-character limit.")
    return value.strip()


# The helpers below convert internal objects into plain dicts (JSON-friendly).
# They choose fields explicitly so nothing unintended is exposed by accident.
def _ingestion_dict(result: Any) -> dict[str, object]:
    """Convert an ingestion result object into a JSON-ready dict."""
    return {
        "source_id": result.source_id,
        "title": result.title,
        "chunk_count": result.chunk_count,
        "content_hash": result.content_hash,
        "source_type": result.source_type,
        "location": result.location,
    }


def _memory_dict(memory: Any) -> dict[str, object]:
    """Convert a saved-memory object into a JSON-ready dict."""
    return {
        "id": memory.id,
        "space_id": memory.space_id,
        "text": memory.text,
        "provenance_type": memory.provenance_type,
        "provenance_id": memory.provenance_id,
        "created_at": memory.created_at,
    }


def _turn_dict(turn: Any) -> dict[str, object]:
    """Convert a conversation-turn object into a JSON-ready dict."""
    return {
        "id": turn.id,
        "conversation_id": turn.conversation_id,
        "space_id": turn.space_id,
        "role": turn.role,
        "text": turn.text,
        "position": turn.position,
        "created_at": turn.created_at,
        "activity": turn.activity,
    }


# ``__all__`` lists the names exported by ``from nexa.web import *``; it marks
# these two as the module's public interface (underscore names are private).
__all__ = ["NexaHTTPServer", "create_server"]
