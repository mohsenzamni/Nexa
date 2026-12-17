"""Behavioral tests for knowledge-space storage and search isolation."""

import tempfile
import unittest
from pathlib import Path

from nexa.storage import KnowledgeStore


class KnowledgeStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = KnowledgeStore(Path(self.temporary_directory.name) / "nexa.db")
        self.alpha = self.store.create_space("Alpha", "alpha")
        self.beta = self.store.create_space("Beta", "beta")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_search_is_restricted_to_explicit_spaces(self):
        self.store.add_source(
            self.alpha, "Alpha budget", ["Atlas budget is 100."], source_id="alpha-doc"
        )
        self.store.add_source(
            self.beta, "Beta budget", ["Atlas budget is 900."], source_id="beta-doc"
        )

        results = self.store.search("Atlas budget", [self.alpha])

        self.assertEqual([result.source_id for result in results], ["alpha-doc"])
        self.assertTrue(all(result.space_id == self.alpha for result in results))

    def test_query_syntax_is_treated_as_search_terms(self):
        self.store.add_source(
            self.alpha, "Alpha budget", ["Atlas budget is 100."], source_id="alpha-doc"
        )

        results = self.store.search('Atlas" OR *:*', [self.alpha])

        self.assertEqual([result.source_id for result in results], ["alpha-doc"])

    def test_empty_or_unknown_scope_fails_closed(self):
        with self.assertRaises(ValueError):
            self.store.search("Atlas", [])
        with self.assertRaises(KeyError):
            self.store.search("Atlas", [self.alpha, "missing"])

    def test_deleting_source_removes_its_search_index_entries(self):
        source_id = self.store.add_source(
            self.alpha, "Alpha budget", ["Atlas budget is 100."], source_id="alpha-doc"
        )
        self.assertTrue(self.store.delete_source(source_id))
        self.assertEqual(self.store.search("Atlas", [self.alpha]), [])

    def test_in_memory_database_persists_between_operations(self):
        store = KnowledgeStore(":memory:")
        space_id = store.create_space("Memory", "memory")
        store.add_source(space_id, "Note", ["persistent local passage"])

        self.assertEqual(len(store.search("persistent", [space_id])), 1)

    def test_search_limit_is_bounded(self):
        with self.assertRaises(ValueError):
            self.store.search("Atlas", [self.alpha], limit=101)

    def test_conversation_memory_is_scoped_and_delete_cascades(self):
        conversation_id = self.store.create_conversation(
            self.alpha,
            "Atlas planning",
        )
        turn_id = self.store.add_conversation_turn(
            conversation_id,
            "user",
            "Remember that the Atlas budget is 100.",
        )
        memory_id = self.store.add_memory(
            self.alpha,
            "Atlas budget is 100.",
            provenance_type="turn",
            provenance_id=turn_id,
            turn_id=turn_id,
            conversation_id=conversation_id,
        )

        memories = self.store.list_memories(self.alpha)
        results = self.store.search_memories("Atlas budget", [self.alpha])
        beta_memories = self.store.search_memories("Atlas", [self.beta])

        self.assertEqual([memory.id for memory in memories], [memory_id])
        self.assertEqual([memory.id for memory in results], [memory_id])
        self.assertEqual(beta_memories, [])
        self.assertTrue(self.store.delete_conversation(conversation_id))
        self.assertEqual(self.store.list_memories(self.alpha), [])

    def test_source_provenance_is_removed_with_source(self):
        source_id = self.store.add_source(
            self.alpha,
            "Atlas budget",
            ["Atlas budget is 100."],
        )
        memory_id = self.store.add_memory(
            self.alpha,
            "Atlas budget is confirmed.",
            provenance_type="source",
            provenance_id=source_id,
            source_id=source_id,
        )

        self.assertTrue(self.store.delete_source(source_id))
        self.assertFalse(self.store.delete_memory(memory_id))
        self.assertEqual(self.store.list_memories(self.alpha), [])

    def test_conversation_compaction_returns_bounded_context(self):
        conversation_id = self.store.create_conversation(self.alpha)
        for position in range(6):
            self.store.add_conversation_turn(
                conversation_id,
                "user" if position % 2 == 0 else "assistant",
                f"Turn {position}",
            )

        summary = self.store.compact_conversation(
            conversation_id,
            "The first turns cover setup and planning.",
            keep_recent=2,
        )
        context = self.store.get_conversation_context(
            conversation_id,
            recent_turn_limit=2,
        )

        self.assertEqual(summary.turn_start, 0)
        self.assertEqual(summary.turn_end, 3)
        self.assertEqual(len(context["summaries"]), 1)
        self.assertEqual(
            [turn.position for turn in context["turns"]],
            [4, 5],
        )


if __name__ == "__main__":
    unittest.main()
