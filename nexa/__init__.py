"""Public core exports for Nexa.

Storage remains the first implemented domain boundary. Higher-level product
features should import this package rather than depending on private modules.
"""

from .storage import (
    ConversationSummary,
    ConversationTurn,
    KnowledgeStore,
    MemoryRecord,
    SearchResult,
)
from .ingestion import (
    IngestionResult,
    chunk_text,
    extract_html_text,
    extract_pdf_text,
    ingest_file,
    ingest_text,
    ingest_url,
)
from .conversations import (
    Citation,
    GroundedAnswer,
    GroundedConversationAgent,
    ToolCall,
)

__all__ = [
    "KnowledgeStore",
    "SearchResult",
    "ConversationTurn",
    "ConversationSummary",
    "MemoryRecord",
    "IngestionResult",
    "Citation",
    "GroundedAnswer",
    "GroundedConversationAgent",
    "ToolCall",
    "chunk_text",
    "extract_html_text",
    "extract_pdf_text",
    "ingest_file",
    "ingest_text",
    "ingest_url",
]
