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


if __name__ == "__main__":
    unittest.main()
