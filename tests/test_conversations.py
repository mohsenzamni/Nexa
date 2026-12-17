"""Behavioral tests for grounded, bounded conversations."""

import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from nexa import (
    GroundedConversationAgent,
    KnowledgeStore,
    SearchResult,
)


class CitedProvider:
    def generate(
        self,
        question: str,
        passages: Sequence[SearchResult],
    ) -> str:
        return f"The budget is 100. [chunk:{passages[0].chunk_id}]"


class UncitedProvider:
    def generate(
        self,
        question: str,
        passages: Sequence[SearchResult],
    ) -> str:
        return "The budget is 100."


class InvalidCitationProvider:
    def generate(
        self,
        question: str,
        passages: Sequence[SearchResult],
    ) -> str:
        return "The budget is 100. [chunk:not-retrieved]"


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = KnowledgeStore(
            Path(self.temporary_directory.name) / "nexa.db"
        )
        self.alpha = self.store.create_space("Alpha", "alpha")
        self.beta = self.store.create_space("Beta", "beta")
        self.store.add_source(
            self.alpha,
            "Alpha budget",
            ["Atlas budget is 100."],
            source_id="alpha-doc",
        )
        self.store.add_source(
            self.beta,
            "Beta budget",
            ["Atlas budget is 900."],
            source_id="beta-doc",
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_answer_requires_provider_consent_and_explicit_scope(self):
        agent = GroundedConversationAgent(self.store, CitedProvider())

        with self.assertRaises(PermissionError):
            agent.answer("What is the Atlas budget?", [self.alpha])
        with self.assertRaises(ValueError):
            agent.answer(
                "What is the Atlas budget?",
                [],
                provider_consent=True,
            )

    def test_answer_is_restricted_to_selected_space_and_citation_is_validated(self):
        agent = GroundedConversationAgent(self.store, CitedProvider())

        answer = agent.answer(
            "Atlas budget",
            [self.alpha],
            provider_consent=True,
        )

        self.assertEqual(len(answer.citations), 1)
        self.assertEqual(answer.citations[0].source_id, "alpha-doc")
        self.assertEqual(answer.citations[0].space_id, self.alpha)
        self.assertEqual(answer.tool_calls[0].tool, "search")
        self.assertEqual(
            answer.tool_calls[0].arguments["space_ids"],
            [self.alpha],
        )

    def test_uncited_or_invalid_answer_abstains(self):
        uncited = GroundedConversationAgent(self.store, UncitedProvider())
        invalid = GroundedConversationAgent(self.store, InvalidCitationProvider())

        uncited_answer = uncited.answer(
            "Atlas budget",
            [self.alpha],
            provider_consent=True,
        )
        invalid_answer = invalid.answer(
            "Atlas budget",
            [self.alpha],
            provider_consent=True,
        )

        self.assertIn("No answer", uncited_answer.text)
        self.assertEqual(uncited_answer.citations, ())
        self.assertIn("No answer", invalid_answer.text)
        self.assertEqual(invalid_answer.citations, ())

    def test_unknown_scope_fails_closed(self):
        agent = GroundedConversationAgent(self.store, CitedProvider())

        with self.assertRaises(KeyError):
            agent.answer(
                "Atlas budget",
                ["missing"],
                provider_consent=True,
            )


if __name__ == "__main__":
    unittest.main()
