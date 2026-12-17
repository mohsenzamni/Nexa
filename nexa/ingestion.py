"""Bounded local ingestion for text, Markdown, and public HTTP(S) pages."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import html
from html.parser import HTMLParser
import ipaddress
import socket
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit
from urllib.request import (
    Request,
    build_opener,
    HTTPHandler,
    HTTPSHandler,
    HTTPRedirectHandler,
)
import ssl

from .storage import KnowledgeStore


DEFAULT_MAX_TEXT_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_CHARS = 1_000
DEFAULT_TIMEOUT_SECONDS = 10
DEFAULT_MAX_REDIRECTS = 5


@dataclass(frozen=True)
class IngestionResult:
    """The persisted result of an ingestion operation."""

    source_id: str
    title: str
    chunk_count: int
    content_hash: str
    source_type: str
    location: str | None


def chunk_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split text into bounded, non-empty chunks at paragraph boundaries."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive.")
    text = text.strip()
    if not text:
        raise ValueError("Source text must not be empty.")

    chunks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"[ \t]+", " ", paragraph.strip())
        if not paragraph:
            continue
        while len(paragraph) > max_chars:
            split_at = paragraph.rfind(" ", 0, max_chars + 1)
            if split_at < max_chars // 2:
                split_at = max_chars
            chunks.append(paragraph[:split_at].strip())
            paragraph = paragraph[split_at:].strip()
        if paragraph:
            chunks.append(paragraph)
    return chunks


def ingest_text(
    store: KnowledgeStore,
    space_id: str,
    title: str,
    text: str,
    *,
    source_id: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    source_type: str = "text",
    location: str | None = None,
) -> IngestionResult:
    """Persist plain text or Markdown as an explicitly scoped source."""
    chunks = chunk_text(text, max_chars)
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    persisted_id = store.add_source(
        space_id,
        title,
        chunks,
        source_id=source_id,
        source_type=source_type,
        location=location,
        content_hash=content_hash,
    )
    return IngestionResult(
        persisted_id,
        title.strip(),
        len(chunks),
        content_hash,
        source_type,
        location,
    )


def ingest_file(
    store: KnowledgeStore,
    space_id: str,
    file_path: str | Path,
    *,
    title: str | None = None,
    max_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_pages: int = 1000,
) -> IngestionResult:
    """Read a bounded UTF-8 text or Markdown file and persist it."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Source file does not exist: {path}")
    if path.suffix.lower() not in {".txt", ".md", ".markdown", ".pdf"}:
        raise ValueError(
            "Unsupported file type. Nexa supports .txt, Markdown, and text-based PDF."
        )
    if path.stat().st_size > max_bytes:
        raise ValueError(f"Source file exceeds the {max_bytes}-byte ingestion limit.")

    if path.suffix.lower() == ".pdf":
        text = extract_pdf_text(path, max_pages=max_pages)
        source_type = "pdf"
    else:
        text = path.read_text(encoding="utf-8-sig")
        source_type = "markdown" if path.suffix.lower() in {".md", ".markdown"} else "text"

    return ingest_text(
        store,
        space_id,
        title or path.name,
        text,
        max_chars=max_chars,
        source_type=source_type,
        location=str(path.resolve()),
    )


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignored_depth = 0
        self._blocks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._ignored_depth += 1
        if tag in {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li", "br"}:
            self._blocks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._ignored_depth:
            self._ignored_depth -= 1
        if tag in {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li"}:
            self._blocks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            self._blocks.append(data)

    def text(self) -> str:
        text = "".join(self._blocks)
        text = html.unescape(text)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.strip()


def extract_html_text(page: str) -> str:
    parser = _TextExtractor()
    parser.feed(page)
    text = parser.text()
    if not text:
        raise ValueError("The URL returned no extractable text.")
    return text


def extract_pdf_text(
    file_path: str | Path,
    *,
    max_pages: int = 1000,
) -> str:
    """Extract text from a bounded text-based PDF with an optional PDF parser."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Source file does not exist: {path}")
    if max_pages < 1:
        raise ValueError("max_pages must be positive.")

    try:
        try:
            from pypdf import PdfReader
        except ImportError:
            from PyPDF2 import PdfReader
    except ImportError as error:
        raise RuntimeError(
            "Text-based PDF ingestion requires the 'pypdf' or 'PyPDF2' package."
        ) from error

    try:
        reader = PdfReader(str(path))
        if len(reader.pages) > max_pages:
            raise ValueError(
                f"PDF exceeds the {max_pages}-page ingestion limit."
            )
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as error:
        raise ValueError(f"Could not extract text from PDF: {error}") from error

    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text:
        raise ValueError(
            "PDF contains no extractable text. Scanned or image-only PDFs are unsupported."
        )
    return text


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> None:
        return None


def _validate_public_url(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        raise ValueError("Only HTTP(S) URLs are supported.")
    if parts.username is not None or parts.password is not None:
        raise ValueError("URLs with credentials are not allowed.")
    if not parts.hostname:
        raise ValueError("URL must include a host.")

    host = parts.hostname
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addresses = {result[4][0] for result in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
    except socket.gaierror as error:
        raise ValueError(f"Could not resolve URL host: {host}") from error
    if not addresses:
        raise ValueError(f"Could not resolve URL host: {host}")
    for address in addresses:
        if not ipaddress.ip_address(address).is_global:
            raise ValueError("URL host resolves to a non-public address.")
    return parts.scheme, host, port


def ingest_url(
    store: KnowledgeStore,
    space_id: str,
    url: str,
    *,
    title: str | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> IngestionResult:
    """Fetch and persist one public HTTP(S) HTML page with bounded resources."""
    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be positive.")
    if max_redirects < 0:
        raise ValueError("max_redirects cannot be negative.")

    current_url = url
    response = None
    opener = build_opener(
        HTTPHandler(),
        HTTPSHandler(context=ssl.create_default_context()),
        _NoRedirectHandler(),
    )
    for redirect_count in range(max_redirects + 1):
        scheme, host, port = _validate_public_url(current_url)
        del scheme, port
        request = Request(
            current_url,
            headers={"User-Agent": "Nexa/1.0", "Accept": "text/html"},
        )
        try:
            response = opener.open(request, timeout=timeout_seconds)
            status = getattr(response, "status", response.getcode())
            if status in {301, 302, 303, 307, 308}:
                if redirect_count == max_redirects:
                    raise ValueError("URL exceeded the redirect limit.")
                location = response.headers.get("Location")
                if not location:
                    raise ValueError("Redirect response did not provide a Location header.")
                current_url = urljoin(current_url, location)
                response.close()
                continue
            content_type = response.headers.get_content_type()
            if content_type != "text/html":
                raise ValueError("URL did not return an HTML document.")
            page = response.read(max_bytes + 1)
            if len(page) > max_bytes:
                raise ValueError(f"URL exceeded the {max_bytes}-byte ingestion limit.")
            break
        except (OSError, ssl.SSLError) as error:
            raise ValueError(f"Could not fetch URL: {error}") from error
    else:
        raise ValueError("URL exceeded the redirect limit.")

    charset = response.headers.get_content_charset() or "utf-8"
    try:
        page_text = page.decode(charset)
    except (LookupError, UnicodeDecodeError) as error:
        raise ValueError("URL returned text with an unsupported encoding.") from error
    finally:
        response.close()

    text = extract_html_text(page_text)
    inferred_title = re.search(r"<title[^>]*>(.*?)</title>", page_text, re.I | re.S)
    page_title = title or (html.unescape(re.sub(r"\s+", " ", inferred_title.group(1))).strip() if inferred_title else host)
    return ingest_text(
        store,
        space_id,
        page_title,
        text,
        max_chars=max_chars,
        source_type="url",
        location=current_url,
    )
