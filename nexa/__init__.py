"""Public core exports for Nexa.

Storage remains the first implemented domain boundary. Higher-level product
features should import this package rather than depending on private modules.

Python background for readers new to the language:
  * A directory containing a file named ``__init__.py`` is a *package*: a
    folder of related modules (``.py`` files) that can be imported as one unit.
    This file runs once, the first time anything does ``import nexa``.
  * Its main job here is to re-export the important names from the internal
    modules so callers can write ``from nexa import KnowledgeStore`` instead
    of ``from nexa.storage import KnowledgeStore``.
"""

# ``import logging`` loads Python's standard-library logging module.
import logging

# ``__name__`` is a built-in variable holding this module's dotted name; for
# this package it is "nexa". ``getLogger`` returns (creating if needed) the
# logger with that name, and ``addHandler(NullHandler())`` attaches a handler
# that discards messages. This is the library-friendly convention: Nexa itself
# never decides where logs go (or prints anything); an application embedding it
# configures real handlers. It also avoids "no handler found" warnings.
logging.getLogger(__name__).addHandler(logging.NullHandler())

# The imports below use *relative* import syntax: the leading dot means "from
# this same package" (nexa), so ``.storage`` is the file nexa/storage.py.
# ``from X import (A, B, C)`` pulls specific names out of module X; the
# parentheses just allow the list to span several lines (trailing comma is
# allowed in Python). Importing the names here is what makes them reachable as
# ``nexa.<Name>``. Imports sit after the logging setup above on purpose (it is
# legal Python; imports do not have to be at the very top).
#
# Storage layer: the SQLite-backed store plus the immutable record types it
# returns (search hits, conversation turns/summaries, memories).
from .storage import (
    ConversationSummary,
    ConversationTurn,
    KnowledgeStore,
    MemoryRecord,
    SearchResult,
)
# Ingestion layer: turning files, text, HTML, PDFs, and public URLs into
# chunks that can be stored and searched.
from .ingestion import (
    IngestionResult,
    chunk_text,
    extract_html_text,
    extract_pdf_text,
    ingest_file,
    ingest_text,
    ingest_url,
)
# Conversation layer: grounded answers that require explicit provider consent
# and validated citations.
from .conversations import (
    Citation,
    GroundedAnswer,
    GroundedConversationAgent,
    ToolCall,
)
# Agent layer: the bounded, read-only, model-directed tool loop.
from .agent import AgentAnswer, AgentService, ToolExecution
# Provider layer: fake (for tests) and OpenAI-compatible model back ends, plus
# configuration, error, and response types.
from .providers import (
    FakeProvider,
    OpenAICompatibleProvider,
    ProviderConfig,
    ProviderError,
    ProviderResponse,
    ProviderToolCall,
    create_provider,
)

# ``__all__`` is a special module-level list of strings naming the module's
# public API. It controls what ``from nexa import *`` exposes, and it signals
# to readers and tools (linters, IDEs) that these names are intentionally
# re-exported rather than imported by accident/unused. Names not listed here
# are still importable, but are considered internal. Keep it in sync with the
# imports above.
__all__ = [
    # Storage
    "KnowledgeStore",
    "SearchResult",
    "ConversationTurn",
    "ConversationSummary",
    "MemoryRecord",
    # Ingestion
    "IngestionResult",
    # Conversations
    "Citation",
    "GroundedAnswer",
    "GroundedConversationAgent",
    "ToolCall",
    # Agent
    "AgentAnswer",
    "AgentService",
    "ToolExecution",
    # Providers
    "ProviderConfig",
    "ProviderError",
    "ProviderResponse",
    "ProviderToolCall",
    "FakeProvider",
    "OpenAICompatibleProvider",
    "create_provider",
    # Ingestion helper functions
    "chunk_text",
    "extract_html_text",
    "extract_pdf_text",
    "ingest_file",
    "ingest_text",
    "ingest_url",
]
