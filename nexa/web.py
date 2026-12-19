"""Loopback-only local HTTP API and static interface for Nexa."""

from __future__ import annotations

import base64
import binascii
import ipaddress
import json
import logging
import mimetypes
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from threading import Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlsplit

from .agent import AgentService
from .ingestion import DEFAULT_MAX_TEXT_BYTES, ingest_file, ingest_text, ingest_url
from .providers import ProviderConfig, ProviderError, create_provider
from .storage import KnowledgeStore


_MAX_REQUEST_BYTES = 36 * 1024 * 1024
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_MAX_UPLOAD_BASE64_CHARS = 4 * ((_MAX_UPLOAD_BYTES + 2) // 3)
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_LOGGER = logging.getLogger(__name__)


class NexaHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        store: KnowledgeStore,
        agent: AgentService,
        config: ProviderConfig,
    ) -> None:
        self.store = store
        self.agent = agent
        self.provider_config = config
        super().__init__(address, NexaRequestHandler)


class NexaRequestHandler(BaseHTTPRequestHandler):
    server: NexaHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        self._dispatch(self._get)

    def do_POST(self) -> None:
        self._dispatch(self._post, state_changing=True)

    def do_PATCH(self) -> None:
        self._dispatch(self._patch, state_changing=True)

    def do_DELETE(self) -> None:
        self._dispatch(self._delete, state_changing=True)

    def _dispatch(self, operation: Any, *, state_changing: bool = False) -> None:
        started = time.monotonic()
        self._response_status = None
        _LOGGER.info("Request started; operation=%s", operation.__name__)
        try:
            if state_changing:
                self._validate_origin()
            operation()
        except PermissionError as error:
            _LOGGER.warning("Request rejected; category=permission")
            self._send_json(403, {"error": str(error)})
        except KeyError as error:
            _LOGGER.warning("Request rejected; category=not_found")
            self._send_json(404, {"error": str(error).strip("'")})
        except FileNotFoundError as error:
            _LOGGER.warning("Request rejected; category=not_found")
            self._send_json(404, {"error": str(error)})
        except ValueError as error:
            _LOGGER.warning("Request rejected; category=invalid_input")
            self._send_json(400, {"error": str(error)})
        except ProviderError as error:
            _LOGGER.warning("Request failed; category=provider")
            self._send_json(502, {"error": str(error)})
        except (sqlite3.Error, OSError, TypeError, RuntimeError) as error:
            _LOGGER.error("Request failed; category=local error_type=%s", type(error).__name__)
            self._send_json(500, {"error": "The local request failed."})
        except Exception as error:
            _LOGGER.error("Request failed; category=unexpected error_type=%s", type(error).__name__)
            raise
        finally:
            _LOGGER.info(
                "Request finished; operation=%s status=%s elapsed_ms=%d",
                operation.__name__, self._response_status,
                int((time.monotonic() - started) * 1000),
            )

    def send_response(self, code: int, message: str | None = None) -> None:
        self._response_status = code
        _LOGGER.info("Response started; status=%d", code)
        super().send_response(code, message)

    def _validate_origin(self) -> None:
        fetch_site = self.headers.get("Sec-Fetch-Site", "").lower()
        if fetch_site == "cross-site":
            raise PermissionError("Cross-site state changes are not allowed.")
        host = self.headers.get("Host", "")
        host_name, host_port = _parse_loopback_authority(host)
        if host_port != self.server.server_port:
            raise PermissionError("Request host does not match the local server.")
        origin = self.headers.get("Origin")
        if origin is None:
            return
        try:
            parts = urlsplit(origin)
            origin_port = parts.port or (443 if parts.scheme == "https" else 80)
            origin_host = (parts.hostname or "").lower()
        except ValueError:
            raise PermissionError("Request origin is not allowed.") from None
        if (
            parts.scheme != "http"
            or origin_host != host_name
            or origin_port != self.server.server_port
            or origin_host not in {"localhost", "127.0.0.1", "::1"}
        ):
            raise PermissionError("Request origin is not allowed.")

    def _get(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            return self._send_static("index.html")
        if path in {"/app.js", "/style.css"}:
            return self._send_static(path[1:])
        parts = _path_parts(path)
        if parts == ["api", "config"]:
            return self._send_json(
                200,
                {
                    "provider": self.server.provider_config.provider,
                    "model": self.server.provider_config.model,
                    "requires_consent": self.server.agent.provider.requires_consent,
                },
            )
        if parts == ["api", "spaces"]:
            return self._send_json(200, {"spaces": self.server.store.list_spaces()})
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
                        "memories": [
                            _memory_dict(item)
                            for item in self.server.store.list_memories(space_id)
                        ]
                    },
                )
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
        self._send_json(404, {"error": "Route not found."})

    def _post(self) -> None:
        parts = _path_parts(urlsplit(self.path).path)
        body = self._read_json()
        if parts == ["api", "spaces"]:
            name = _required_string(body, "name", limit=200)
            space_id = self.server.store.create_space(name)
            return self._send_json(
                201,
                {"space": next(
                    item
                    for item in self.server.store.list_spaces()
                    if item["id"] == space_id
                )},
            )
        if len(parts) == 4 and parts[:2] == ["api", "spaces"]:
            space_id, action = parts[2], parts[3]
            if action == "sources" and body.get("kind") == "text":
                title = _required_string(body, "title", limit=500)
                text = _required_string(body, "text", limit=DEFAULT_MAX_TEXT_BYTES)
                _LOGGER.info("Ingestion started; kind=text")
                result = ingest_text(
                    self.server.store, space_id, title, text, source_type="text"
                )
                _LOGGER.info("Ingestion finished; kind=text chunks=%d", result.chunk_count)
                return self._send_json(201, {"ingestion": _ingestion_dict(result)})
            if action == "sources" and body.get("kind") == "url":
                url = _required_string(body, "url", limit=4000)
                _LOGGER.info("Ingestion started; kind=url")
                result = ingest_url(self.server.store, space_id, url)
                _LOGGER.info("Ingestion finished; kind=url chunks=%d", result.chunk_count)
                return self._send_json(201, {"ingestion": _ingestion_dict(result)})
            if action == "sources" and body.get("kind") == "file":
                _LOGGER.info("Ingestion started; kind=file")
                return self._ingest_upload(space_id, body)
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
        if len(parts) == 4 and parts[:2] == ["api", "conversations"] and parts[3] == "messages":
            conversation_id = parts[2]
            question = _required_string(body, "question", limit=20_000)
            consent = body.get("provider_consent", False)
            if not isinstance(consent, bool):
                raise ValueError("provider_consent must be a boolean.")
            if self.server.agent.provider.requires_consent and not consent:
                raise PermissionError(
                    "Before sending, consent is required to share the question, "
                    "recent conversation context, and any retrieved passages with "
                    "the configured external provider."
                )
            user_turn_id = self.server.store.add_conversation_turn(
                conversation_id, "user", question
            )
            answer = self.server.agent.answer(
                conversation_id, question, provider_consent=consent
            )
            assistant_turn_id = self.server.store.add_conversation_turn(
                conversation_id,
                "assistant",
                answer.text,
                activity={
                    "grounded": answer.grounded,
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
            return self._send_json(
                200,
                {
                    "user_turn_id": user_turn_id,
                    "assistant_turn_id": assistant_turn_id,
                    "answer": answer.text,
                    "grounded": answer.grounded,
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
        parts = _path_parts(urlsplit(self.path).path)
        if len(parts) != 3 or parts[:2] != ["api", "spaces"]:
            return self._send_json(404, {"error": "Route not found."})
        body = self._read_json()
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
        turns = self.server.store.list_conversation_turns(str(conversation["id"]))
        space_ids = [str(conversation["space_id"])]
        rendered: list[dict[str, object]] = []
        for turn in turns:
            data = _turn_dict(turn)
            activity = turn.activity
            if activity and isinstance(activity.get("citations"), list):
                requested_citations = activity["citations"]
                citations = []
                for citation in requested_citations:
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
                data["activity"] = {
                    **activity,
                    "citations": citations,
                    "deleted_citation_count": len(requested_citations) - len(citations),
                }
            rendered.append(data)
        return rendered

    def _delete(self) -> None:
        parts = _path_parts(urlsplit(self.path).path)
        if len(parts) == 3 and parts[:2] == ["api", "spaces"]:
            deleted = self.server.store.delete_space(parts[2])
        elif len(parts) == 3 and parts[:2] == ["api", "sources"]:
            deleted = self.server.store.delete_source(parts[2])
        elif len(parts) == 3 and parts[:2] == ["api", "conversations"]:
            deleted = self.server.store.delete_conversation(parts[2])
        elif len(parts) == 3 and parts[:2] == ["api", "memories"]:
            space_id = self.headers.get("X-Nexa-Space", "")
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
        filename = _required_string(body, "filename", limit=255)
        encoded = _required_string(
            body, "content_base64", limit=_MAX_UPLOAD_BASE64_CHARS
        )
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("Uploaded file data is not valid base64.") from None
        if not data:
            raise ValueError("Uploaded file must not be empty.")
        if len(data) > _MAX_UPLOAD_BYTES:
            raise ValueError("Uploaded file exceeds the 25 MB limit.")
        suffix = Path(filename).suffix.lower()
        if suffix not in {".txt", ".md", ".markdown", ".pdf"}:
            raise ValueError(
                "Unsupported file type. Nexa supports .txt, Markdown, and text-based PDF."
            )
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=suffix, prefix="nexa-upload-", delete=False
            ) as file:
                file.write(data)
                temporary_path = Path(file.name)
            result = ingest_file(
                self.server.store,
                space_id,
                temporary_path,
                title=Path(filename).name,
                source_location=Path(filename).name,
                max_bytes=_MAX_UPLOAD_BYTES,
            )
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        _LOGGER.info("Ingestion finished; kind=file chunks=%d", result.chunk_count)
        self._send_json(201, {"ingestion": _ingestion_dict(result)})

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("Content-Length is invalid.") from None
        if length < 1:
            raise ValueError("Request body must be a JSON object.")
        if length > _MAX_REQUEST_BYTES:
            raise ValueError("Request body exceeds the 36 MB limit.")
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise ValueError("Content-Type must be application/json.")
        try:
            body = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("Request body must contain valid JSON.") from None
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object.")
        return body

    def _send_static(self, filename: str) -> None:
        path = (_STATIC_DIR / filename).resolve()
        if path.parent != _STATIC_DIR.resolve() or not path.is_file():
            return self._send_json(404, {"error": "Not found."})
        content = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self._security_headers()
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, status: int, payload: object) -> None:
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._security_headers()
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; connect-src 'self'; img-src 'self' data:; "
            "style-src 'self'; script-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'",
        )
        self.send_header("Cache-Control", "no-store")


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    database_path: str | Path | None = None,
    config: ProviderConfig | None = None,
    store: KnowledgeStore | None = None,
    agent: AgentService | None = None,
) -> NexaHTTPServer:
    if not 0 <= port <= 65535:
        raise ValueError("Server port must be between 0 and 65535.")
    try:
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError("Nexa must bind to a loopback address.")
    except ValueError as error:
        if str(error) == "Nexa must bind to a loopback address.":
            raise
        raise ValueError("Nexa must bind to a loopback address.") from error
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
    try:
        parsed = urlsplit("//" + value)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        raise PermissionError("Request host is not allowed.") from None
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise PermissionError("Request host is not allowed.")
    return host, port or 80


def _path_parts(path: str) -> list[str]:
    return [unquote(part) for part in path.split("/") if part]


def _required_string(
    body: dict[str, Any], key: str, *, limit: int
) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string.")
    if len(value) > limit:
        raise ValueError(f"{key} exceeds the {limit}-character limit.")
    return value.strip()


def _ingestion_dict(result: Any) -> dict[str, object]:
    return {
        "source_id": result.source_id,
        "title": result.title,
        "chunk_count": result.chunk_count,
        "content_hash": result.content_hash,
        "source_type": result.source_type,
        "location": result.location,
    }


def _memory_dict(memory: Any) -> dict[str, object]:
    return {
        "id": memory.id,
        "space_id": memory.space_id,
        "text": memory.text,
        "provenance_type": memory.provenance_type,
        "provenance_id": memory.provenance_id,
        "created_at": memory.created_at,
    }


def _turn_dict(turn: Any) -> dict[str, object]:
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


__all__ = ["NexaHTTPServer", "create_server"]
