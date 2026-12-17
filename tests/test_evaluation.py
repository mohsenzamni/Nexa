"""Behavioral tests for retrieval dataset validation and reporting."""

import unittest

from nexa.evaluation import (
    DEFAULT_DATASET,
    evaluate_dataset,
    load_dataset,
    populate_corpus,
    _validate_dataset,
)
from nexa.storage import KnowledgeStore


class RetrievalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = load_dataset(DEFAULT_DATASET)
        self.store = KnowledgeStore(":memory:")
        populate_corpus(self.store, self.dataset)

    def test_versioned_evaluation_split_reports_metrics_and_case_evidence(self):
        report = evaluate_dataset(self.store, self.dataset, "evaluation", top_k=3)

        self.assertEqual(report["dataset_version"], "retrieval-v1")
        self.assertEqual(report["case_count"], 4)
        self.assertEqual(report["answerable_case_count"], 3)
        self.assertEqual(report["unanswerable_case_count"], 1)
        self.assertEqual(report["mean_recall_at_k"], 1.0)
        self.assertEqual(report["mean_precision_at_k"], 0.8333)
        self.assertEqual(report["mean_reciprocal_rank"], 1.0)
        self.assertEqual(report["cross_space_leakage_count"], 0)
        self.assertEqual(report["unanswerable_with_results"], 0)
        budget_case = next(
            case for case in report["cases"] if case["case_id"] == "eval-beta-budget"
        )
        self.assertEqual(budget_case["retrieved_chunk_ids"][0], "beta-budget-2025")
        self.assertEqual(budget_case["precision_at_k"], 0.5)

    def test_evaluation_rejects_missing_split_and_invalid_k(self):
        with self.assertRaises(ValueError):
            evaluate_dataset(self.store, self.dataset, "missing")
        with self.assertRaises(ValueError):
            evaluate_dataset(self.store, self.dataset, "evaluation", top_k=0)

    def test_reports_are_repeatable_for_the_same_dataset_and_configuration(self):
        first = evaluate_dataset(self.store, self.dataset, "development", top_k=3)
        second = evaluate_dataset(self.store, self.dataset, "development", top_k=3)

        self.assertEqual(first, second)

    def test_dataset_rejects_relevance_labels_outside_selected_spaces(self):
        invalid_dataset = {
            **self.dataset,
            "cases": [
                {
                    "id": "invalid-scope",
                    "split": "evaluation",
                    "query": "Atlas budget",
                    "space_ids": ["space-alpha"],
                    "relevant_chunk_ids": ["beta-budget-2025"],
                }
            ],
        }

        with self.assertRaisesRegex(ValueError, "outside its selected spaces"):
            _validate_dataset(invalid_dataset)


if __name__ == "__main__":
    unittest.main()
