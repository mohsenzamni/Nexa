"""Bounded local ingestion for text, Markdown, and public HTTP(S) pages."""

# MODULE OVERVIEW (for readers new to Python)
# -------------------------------------------
# "Ingestion" means turning outside content (a text/Markdown/PDF file or a web
# page) into small searchable "chunks" stored in the SQLite-backed
# KnowledgeStore. Everything here is deliberately *bounded*: limits on file
# size, page count, chunk length, redirects, and timeouts stop a huge or
# hostile input from exhausting memory or time.
#
# URL ingestion is the riskiest part, because the server fetches a
# user-supplied address. The code defends against SSRF (Server-Side Request
# Forgery: tricking the app into calling internal services such as
# localhost, a private network, or a cloud metadata address) by:
#   1. allowing only http/https and rejecting URLs with embedded credentials;
#   2. resolving the host name and rejecting any non-public IP address;
#   3. "pinning" the actual TCP connection to the IP that was validated, so a
#      second DNS lookup cannot return a different (internal) address
#      ("DNS rebinding");
#   4. re-validating every redirect target the same way, up to a limit.
#
# Python notes used throughout this file:
#   * A leading underscore in a name (e.g. _resolve_public_url) is a
#     convention meaning "private to this module"; Python does not enforce it.
#   * Triple-quoted strings directly under a def/class/module are
#     "docstrings": documentation that tools and help() can read.

# `from __future__ import annotations` makes type hints (the `: str`, `-> int`
# parts) be stored as plain text and evaluated lazily. It lets newer hint
# syntax such as `str | None` ("a string or None") work on older Pythons.
from __future__ import annotations

# `from X import Y` copies one name out of module X so it can be used directly.
# `import X` makes the whole module available as `X.something`.
from dataclasses import dataclass
import hashlib
import html
from html.parser import HTMLParser
import http.client
import ipaddress
from email.message import Message
import socket
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit
import ssl

# The leading dot means "relative import": the `storage` module that lives in
# this same package (the `nexa` folder).
from .storage import KnowledgeStore


# Module-level constants. Python has no real constants; ALL_CAPS is only a
# naming convention. Underscores inside numbers (1_000) are just visual
# separators. 5 * 1024 * 1024 is 5 MiB.
DEFAULT_MAX_TEXT_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_CHARS = 1_000
DEFAULT_TIMEOUT_SECONDS = 10
DEFAULT_MAX_REDIRECTS = 5


# `@dataclass(frozen=True)` is a *decorator*: a function applied to the class
# right below it. `dataclass` auto-generates __init__, __repr__ and __eq__
# from the annotated fields, so this class is just a typed record.
# `frozen=True` makes instances immutable (assigning to a field raises an
# error), which keeps results from being altered after creation.
@dataclass(frozen=True)
class IngestionResult:
    """The persisted result of an ingestion operation."""

    # Field declarations: `name: type`. `str | None` means the value may be a
    # string or the special "no value" object None.
    source_id: str
    title: str
    chunk_count: int
    content_hash: str
    source_type: str
    location: str | None


def chunk_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split text into bounded, non-empty chunks at paragraph boundaries.

    Invariant: every returned chunk is non-empty and at most ``max_chars``
    characters long, so downstream indexing never sees unbounded passages.
    Search results cite these chunks, so keeping them small keeps evidence
    focused. Raises ValueError for a non-positive limit or empty text.
    """
    # `raise` signals an error (an "exception"); callers handle it with
    # try/except or let it propagate. ValueError means "bad argument value".
    if max_chars < 1:
        raise ValueError("max_chars must be positive.")
    # Strings are immutable in Python: strip() returns a new string without
    # leading/trailing whitespace, and we rebind the name `text` to it.
    text = text.strip()
    if not text:
        raise ValueError("Source text must not be empty.")

    # `chunks: list[str] = []` creates an empty list with a type hint saying
    # it holds strings.
    chunks: list[str] = []
    # re.split uses a regular expression (regex). The r"..." prefix makes a
    # "raw string" so backslashes reach the regex engine untouched.
    # \n = newline, \s* = any amount of whitespace, so the pattern matches a
    # blank line, i.e. a paragraph break.
    for paragraph in re.split(r"\n\s*\n", text):
        # Collapse runs of spaces/tabs ([ \t]+ = one or more) into one space.
        paragraph = re.sub(r"[ \t]+", " ", paragraph.strip())
        if not paragraph:
            continue
        # Over-long paragraphs are cut into pieces of at most max_chars.
        while len(paragraph) > max_chars:
            # str.rfind(sub, start, end) finds the LAST space in that range
            # (or -1), so we prefer cutting between words.
            split_at = paragraph.rfind(" ", 0, max_chars + 1)
            # `//` is integer (floor) division. If the nearest space is too
            # early (or missing), a hard cut at max_chars is used instead so
            # chunks are not tiny.
            if split_at < max_chars // 2:
                split_at = max_chars
            # Slicing: s[:n] is the first n characters, s[n:] is the rest.
            chunks.append(paragraph[:split_at].strip())
            paragraph = paragraph[split_at:].strip()
        if paragraph:
            chunks.append(paragraph)
    return chunks


# In a parameter list, a bare `*` means every parameter after it must be passed
# by keyword (e.g. `ingest_text(..., max_chars=500)`), never by position. This
# prevents mixing up similar-looking arguments. `= value` gives a default.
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
    """Persist plain text or Markdown as an explicitly scoped source.

    The caller must name the knowledge space (``space_id``); content is never
    stored in an implicit or default space. A SHA-256 hash of the original
    text is stored so the source's content can be identified later.
    """
    chunks = chunk_text(text, max_chars)
    # Hash functions need bytes, so the string is encoded to UTF-8 first;
    # hexdigest() renders the digest as a hexadecimal text string.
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
    source_location: str | None = None,
    max_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_pages: int = 1000,
) -> IngestionResult:
    """Read a bounded UTF-8 text or Markdown file and persist it.

    Bounds: only allowlisted extensions are accepted, the file size is
    checked *before* reading it, and PDFs are limited by page count.
    """
    # Path is an object-oriented file path (from pathlib). `str | Path` in the
    # signature means either type is accepted.
    path = Path(file_path)
    if not path.is_file():
        # An f-string (f"...") substitutes {expressions} into the text.
        raise FileNotFoundError(f"Source file does not exist: {path}")
    # `{...}` with comma-separated items is a *set* literal; `in` tests
    # membership. Lower-casing makes the check case-insensitive.
    if path.suffix.lower() not in {".txt", ".md", ".markdown", ".pdf"}:
        raise ValueError(
            "Unsupported file type. Nexa supports .txt, Markdown, and text-based PDF."
        )
    # Check the size on disk first so an oversized file is never loaded.
    if path.stat().st_size > max_bytes:
        raise ValueError(f"Source file exceeds the {max_bytes}-byte ingestion limit.")

    if path.suffix.lower() == ".pdf":
        text = extract_pdf_text(path, max_pages=max_pages)
        source_type = "pdf"
    else:
        # "utf-8-sig" decodes UTF-8 and silently drops a leading byte-order
        # mark (BOM) that some editors add.
        text = path.read_text(encoding="utf-8-sig")
        # Conditional expression: `A if condition else B`.
        source_type = "markdown" if path.suffix.lower() in {".md", ".markdown"} else "text"

    # `title or path.name`: `or` returns the first "truthy" operand, so an
    # empty/None title falls back to the file name. `.resolve()` makes the
    # path absolute.
    return ingest_text(
        store,
        space_id,
        title or path.name,
        text,
        max_chars=max_chars,
        source_type=source_type,
        location=source_location or str(path.resolve()),
    )


class _TextExtractor(HTMLParser):
    """Collect visible text from HTML, skipping scripts and styles.

    `class _TextExtractor(HTMLParser)` means this class *inherits* from the
    standard-library HTMLParser. The parser walks the HTML and calls the
    handle_* methods below as it meets start tags, end tags and text; we
    override them ("method overriding") to build up plain text. Scripts and
    styles are ignored so page code is not indexed as knowledge.
    """

    # __init__ is the constructor, run when an instance is created. `self` is
    # the instance being built (like `this` in other languages) and must be
    # the first parameter of every method.
    def __init__(self) -> None:
        # super() calls the parent class's version of this method.
        super().__init__(convert_charrefs=True)
        # How many <script>/<style>/<noscript> elements we are currently
        # inside; text is dropped while this is non-zero.
        self._ignored_depth = 0
        self._blocks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            # `+=` increments in place.
            self._ignored_depth += 1
        # Block-level tags insert a newline so paragraphs stay separated.
        if tag in {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li", "br"}:
            self._blocks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        # `and self._ignored_depth` is truthy only when depth is non-zero,
        # which stops the counter going negative on malformed HTML.
        if tag in {"script", "style", "noscript"} and self._ignored_depth:
            self._ignored_depth -= 1
        if tag in {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li"}:
            self._blocks.append("\n")

    def handle_data(self, data: str) -> None:
        # `not 0` is True, so text is kept only outside ignored elements.
        if not self._ignored_depth:
            self._blocks.append(data)

    def text(self) -> str:
        """Join the collected pieces and tidy whitespace."""
        text = "".join(self._blocks)
        text = html.unescape(text)
        # Regex cleanups: strip spaces before a newline, limit blank lines
        # to one ({3,} = three or more), and squeeze repeated spaces/tabs.
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.strip()


def extract_html_text(page: str) -> str:
    """Return the visible text of an HTML page, or raise if there is none."""
    parser = _TextExtractor()
    # feed() pushes the HTML through the parser, triggering the handle_*
    # callbacks defined above.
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
    """Extract text from a bounded text-based PDF with an optional PDF parser.

    The PDF library is an *optional* dependency, imported lazily so Nexa works
    without it for other source types.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Source file does not exist: {path}")
    if max_pages < 1:
        raise ValueError("max_pages must be positive.")

    # try/except catches exceptions. The inner `try` prefers `pypdf` and falls
    # back to its older name `PyPDF2`; importing inside a function delays the
    # import until needed. If neither exists, ImportError reaches the outer
    # handler, which re-raises a friendlier RuntimeError.
    try:
        try:
            from pypdf import PdfReader
        except ImportError:
            from PyPDF2 import PdfReader
    except ImportError as error:
        # `raise ... from error` chains the original exception as the cause,
        # so debugging output shows both.
        raise RuntimeError(
            "Text-based PDF ingestion requires the 'pypdf' or 'PyPDF2' package."
        ) from error

    try:
        reader = PdfReader(str(path))
        # Enforce the page bound before extracting any text. (This ValueError
        # is itself caught by the `except Exception` below and re-wrapped, so
        # the final message is prefixed with "Could not extract text".)
        if len(reader.pages) > max_pages:
            raise ValueError(
                f"PDF exceeds the {max_pages}-page ingestion limit."
            )
        # List comprehension: builds a list by looping. `x or ""` replaces a
        # None result (page without text) with an empty string.
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as error:
        # Malformed PDFs can fail in many library-specific ways, so any
        # Exception is converted to one predictable ValueError.
        raise ValueError(f"Could not extract text from PDF: {error}") from error

    # The comprehension has an `if` filter that drops blank pages; the
    # generator-style expression feeds str.join, which glues pieces together
    # with a blank line between pages.
    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text:
        raise ValueError(
            "PDF contains no extractable text. Scanned or image-only PDFs are unsupported."
        )
    return text


def _resolve_public_url(url: str) -> tuple[str, str, int, tuple[str, ...]]:
    """Validate a URL and resolve it to public IP addresses only (SSRF guard).

    Returns (scheme, host, port, addresses). Raises ValueError if the scheme
    is not http/https, the URL embeds credentials, has no host, cannot be
    resolved, or if ANY resolved address is not globally routable (loopback,
    private ranges, link-local/metadata addresses, etc.). The returned
    addresses are what the caller must connect to, so the check and the
    connection use the same IPs.
    """
    # urlsplit breaks a URL into parts: scheme, netloc, path, query, etc.
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        raise ValueError("Only HTTP(S) URLs are supported.")
    if parts.username is not None or parts.password is not None:
        raise ValueError("URLs with credentials are not allowed.")
    if not parts.hostname:
        raise ValueError("URL must include a host.")

    host = parts.hostname
    # Use the explicit port if present, otherwise the scheme's default.
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        # DNS lookup. getaddrinfo returns tuples whose element [4][0] is the IP
        # address. The inner generator expression extracts those, and
        # dict.fromkeys(...) is an idiom that removes duplicates while keeping
        # order (dict keys are unique and ordered). tuple(...) freezes it.
        addresses = tuple(dict.fromkeys(
            result[4][0]
            for result in socket.getaddrinfo(
                host, port, type=socket.SOCK_STREAM
            )
        ))
    except socket.gaierror as error:
        raise ValueError("Could not resolve URL host.") from error
    if not addresses:
        raise ValueError("Could not resolve URL host.")
    # Every address must be public: if a name maps to even one internal IP,
    # the whole URL is rejected. `is_global` is False for private, loopback,
    # link-local and other reserved ranges.
    for address in addresses:
        if not ipaddress.ip_address(address).is_global:
            raise ValueError("URL host resolves to a non-public address.")
    return parts.scheme, host, port, addresses


def _validate_public_url(url: str) -> tuple[str, str, int]:
    """Validate a URL and return its origin (kept for caller compatibility)."""
    # `_` is a conventional name for a value we deliberately ignore; this
    # unpacks the 4-tuple but keeps only the first three items.
    scheme, host, port, _ = _resolve_public_url(url)
    return scheme, host, port


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection that always connects to one pre-validated IP address.

    Normally the library would look the host name up again at connect time,
    which an attacker could answer differently (DNS rebinding). Overriding
    connect() so it dials the already-validated IP closes that gap, while the
    Host header still carries the original name.
    """

    def __init__(self, host: str, port: int, address: str, timeout: int) -> None:
        super().__init__(host, port, timeout=timeout)
        self._validated_address = address

    def connect(self) -> None:
        # Connect to the pinned IP, not to the host name.
        self.sock = socket.create_connection(
            (self._validated_address, self.port), self.timeout
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS variant of the pinned connection.

    It connects to the validated IP but performs the TLS handshake using the
    original host name (`server_hostname`), so certificate and name checks
    still apply to the real site.
    """

    def __init__(
        self,
        host: str,
        port: int,
        address: str,
        timeout: int,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host, port, timeout=timeout, context=context)
        self._validated_address = address

    def connect(self) -> None:
        raw_socket = socket.create_connection(
            (self._validated_address, self.port), self.timeout
        )
        try:
            self.sock = self._context.wrap_socket(
                raw_socket, server_hostname=self.host
            )
        except Exception:
            # Don't leak the open socket if the TLS handshake fails; a bare
            # `raise` re-raises the same exception after cleanup.
            raw_socket.close()
            raise


def _fetch_public_page(
    url: str, addresses: tuple[str, ...], timeout_seconds: int, max_bytes: int
) -> tuple[int, str, str | None, bytes]:
    """Make one bounded GET request using pinned, pre-validated addresses.

    Returns (status, content_type, location_header, body). Redirect bodies
    are not read, and at most max_bytes + 1 bytes of any body are read (the
    extra byte lets the caller detect "too large" without downloading more).
    Tries each validated address in turn and raises ValueError if all fail.
    """
    parts = urlsplit(url)
    scheme = parts.scheme
    host = parts.hostname or ""
    port = parts.port or (443 if scheme == "https" else 80)
    # The request target is path + optional query string.
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    # IPv6 literals contain ":" and need square brackets in a Host header;
    # a non-default port is appended as ":port".
    host_header = f"[{host}]" if ":" in host else host
    if port != (443 if scheme == "https" else 80):
        host_header += f":{port}"
    # `A | B` in a type hint means "either type"; None means no error yet.
    last_error: OSError | http.client.HTTPException | None = None
    for address in addresses:
        connection: http.client.HTTPConnection
        if scheme == "https":
            connection = _PinnedHTTPSConnection(
                host,
                port,
                address,
                timeout_seconds,
                ssl.create_default_context(),
            )
        else:
            connection = _PinnedHTTPConnection(host, port, address, timeout_seconds)
        try:
            connection.request(
                "GET",
                target,
                headers={
                    "Host": host_header,
                    "User-Agent": "Nexa/1.0",
                    "Accept": "text/html",
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            content_type = response.getheader("Content-Type", "")
            # Redirect responses carry no body we need, so skip reading.
            body = (
                b""
                if response.status in {301, 302, 303, 307, 308}
                else response.read(max_bytes + 1)
            )
            # The returned tuple leaves the function immediately; `finally`
            # below still runs first to close the connection.
            return (
                response.status,
                content_type,
                response.getheader("Location"),
                body,
            )
        # `except (A, B) as error` catches either exception type. On network
        # failure we remember the error and try the next address.
        except (OSError, http.client.HTTPException) as error:
            last_error = error
        # `finally` always runs, whether the try block returned or raised,
        # so the connection is always closed.
        finally:
            connection.close()
    raise ValueError("Could not fetch URL (connection or TLS error).") from last_error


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
    """Fetch and persist one public HTTP(S) HTML page with bounded resources.

    Safeguards: positive timeout/size limits, a redirect cap, every hop
    re-validated as a public address and connected to by pinned IP, an
    HTML-only content-type check, a response-size cap, and a decoding check.
    Redirects are followed manually (not by the HTTP library) precisely so
    each new URL passes the SSRF checks.
    """
    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be positive.")
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive.")
    if max_redirects < 0:
        raise ValueError("max_redirects cannot be negative.")

    current_url = url
    page = b""
    charset = "utf-8"
    final_host = ""
    # `range(n)` yields 0..n-1; here one initial request plus up to
    # max_redirects follow-ups.
    for redirect_count in range(max_redirects + 1):
        # Validate (and resolve) the URL again on every hop.
        scheme, host, _, addresses = _resolve_public_url(current_url)
        status, content_type, location, page = _fetch_public_page(
            current_url, addresses, timeout_seconds, max_bytes
        )
        if status in {301, 302, 303, 307, 308}:
            if redirect_count == max_redirects:
                raise ValueError("URL exceeded the redirect limit.")
            if not location:
                raise ValueError("Redirect response did not provide a Location header.")
            # urljoin resolves relative Location values against the current
            # URL; `continue` jumps to the next loop iteration.
            current_url = urljoin(current_url, location)
            continue
        if status < 200 or status >= 300:
            raise ValueError(f"URL request failed (HTTP {status}).")
        # Reuse the email library's header parser to extract the MIME type
        # (e.g. "text/html") and charset from a Content-Type header.
        message = Message()
        message["content-type"] = content_type
        if message.get_content_type() != "text/html":
            raise ValueError("URL did not return an HTML document.")
        # The fetch read max_bytes + 1 bytes, so exceeding max_bytes here
        # means the page is too large.
        if len(page) > max_bytes:
            raise ValueError(f"URL exceeded the {max_bytes}-byte ingestion limit.")
        charset = message.get_content_charset() or "utf-8"
        final_host = host
        break
    # `for ... else`: the else block runs only if the loop finished WITHOUT
    # `break`, i.e. every iteration was a redirect.
    else:
        raise ValueError("URL exceeded the redirect limit.")

    try:
        # bytes.decode turns raw bytes into text using the declared charset.
        page_text = page.decode(charset)
    except (LookupError, UnicodeDecodeError) as error:
        raise ValueError("URL returned text with an unsupported encoding.") from error

    text = extract_html_text(page_text)
    # Regex flags: re.I = ignore case, re.S = let "." match newlines.
    # `(.*?)` is a lazy capture group: the shortest text between <title ...>
    # and </title>. group(1) returns that captured text.
    inferred_title = re.search(r"<title[^>]*>(.*?)</title>", page_text, re.I | re.S)
    # Title priority: explicit title argument, else the page's <title>
    # (whitespace collapsed, HTML entities decoded), else the host name.
    page_title = title or (html.unescape(re.sub(r"\s+", " ", inferred_title.group(1))).strip() if inferred_title else final_host)
    return ingest_text(
        store,
        space_id,
        page_title,
        text,
        max_chars=max_chars,
        source_type="url",
        location=current_url,
    )
