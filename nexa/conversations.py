"""Grounded, bounded conversations over explicitly selected knowledge spaces."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol, Sequence

from .storage import KnowledgeStore, SearchResult


@dataclass(frozen=True)
class Citation:
    """A citation that was validated against passages retrieved for this request."""

    chunk_id: str
    source_id: str
    space_id: str
    title: str
    text: str


@dataclass(frozen=True)
class ToolCall:
    """A visible record of one bounded read-only search execution."""

    tool: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class GroundedAnswer:
    """An answer, valid citations, and the tool executions used to produce it."""

    text: str
    citations: tuple[Citation, ...]
    tool_calls: tuple[ToolCall, ...]


class ModelProvider(Protocol):
    """Small provider boundary for generating a grounded answer."""

    def generate(
        self,
        question: str,
        passages: Sequence[SearchResult],
    ) -> str:
        """Return answer text with citations in [chunk:<chunk_id>] format."""


class _SearchTool:
    def __init__(self, store: KnowledgeStore, limit: int) -> None:
        self.store = store
        self.limit = limit

    def search(
        self,
        query: str,
        space_ids: Sequence[str],
    ) -> tuple[list[SearchResult], ToolCall]:
        results = self.store.search(query, space_ids, limit=self.limit)
        call = ToolCall(
            "search",
            {
                "query": query,
                "space_ids": list(space_ids),
                "limit": self.limit,
            },
        )
        return results, call


class GroundedConversationAgent:
    """A bounded read-only agent that requires consent and explicit spaces."""

    def __init__(
        self,
        store: KnowledgeStore,
        provider: ModelProvider,
        *,
        retrieval_limit: int = 5,
    ) -> None:
        if retrieval_limit < 1 or retrieval_limit > 100:
            raise ValueError("retrieval_limit must be between 1 and 100.")
        self.store = store
        self.provider = provider
        self._search_tool = _SearchTool(store, retrieval_limit)

    def answer(
        self,
        question: str,
        space_ids: Sequence[str],
        *,
        provider_consent: bool = False,
    ) -> GroundedAnswer:
        """Retrieve once, ask the configured provider, and validate citations."""
        if not provider_consent:
            raise PermissionError("Provider use requires explicit consent.")
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        explicit_spaces = list(dict.fromkeys(space_ids))
        if not explicit_spaces:
            raise ValueError("At least one knowledge space must be selected.")
        for space_id in explicit_spaces:
            if not isinstance(space_id, str) or not space_id:
                raise ValueError("Knowledge space IDs must be non-empty strings.")

        known_ids = {space["id"] for space in self.store.list_spaces()}
        if any(space_id not in known_ids for space_id in explicit_spaces):
            raise KeyError("One or more selected knowledge spaces are unknown.")

        retrieved, tool_call = self._search_tool.search(question, explicit_spaces)
        if not retrieved:
            return GroundedAnswer(
                "No supporting evidence was found.",
                (),
                (tool_call,),
            )

        provider_text = self.provider.generate(question, retrieved).strip()
        if not provider_text:
            return GroundedAnswer(
                "No answer could be grounded in the retrieved evidence.",
                (),
                (tool_call,),
            )

        valid_by_id = {result.chunk_id: result for result in retrieved}
        citation_ids: list[str] = []
        for marker in re.findall(r"\[chunk:([^\]]+)\]", provider_text):
            if marker in valid_by_id and marker not in citation_ids:
                citation_ids.append(marker)

        citations = tuple(
            Citation(
                chunk_id=result.chunk_id,
                source_id=result.source_id,
                space_id=result.space_id,
                title=result.title,
                text=result.text,
            )
            for chunk_id in citation_ids
            for result in (valid_by_id[chunk_id],)
        )

        # Invalid markers must not remain as plausible citations.
        cleaned_text = re.sub(
            r"\[chunk:([^\]]+)\]",
            lambda match: (
                match.group(0) if match.group(1) in valid_by_id else ""
            ),
            provider_text,
        ).strip()
        if not citations:
            return GroundedAnswer(
                "No answer could be grounded in the retrieved evidence.",
                (),
                (tool_call,),
            )
        return GroundedAnswer(cleaned_text, citations, (tool_call,))
