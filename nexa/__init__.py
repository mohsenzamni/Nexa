"""Public core exports for Nexa.

Storage remains the first implemented domain boundary. Higher-level product
features should import this package rather than depending on private modules.
"""

from .storage import KnowledgeStore, SearchResult

__all__ = ["KnowledgeStore", "SearchResult"]
