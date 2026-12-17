"""Reproducible, dependency-free evaluation for lexical retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from .storage import KnowledgeStore


DEFAULT_DATASET = (
    Path(__file__).resolve().parent.parent / "evaluation" / "data" / "retrieval-v1.json"
)


def load_dataset(path: str | Path = DEFAULT_DATASET) -> dict[str, Any]:
    """Load JSON and reject malformed corpus or case relationships."""
    dataset_path = Path(path)
    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)
    _validate_dataset(dataset)
    return dataset


def _validate_dataset(dataset: dict[str, Any]) -> None:
    """Validate IDs and scopes before a case can influence stored results."""
    if not isinstance(dataset, dict):
        raise ValueError("Evaluation dataset must be a JSON object.")
    if not isinstance(dataset.get("version"), str) or not dataset["version"]:
        raise ValueError("Evaluation dataset must declare a non-empty version.")
    if not isinstance(dataset.get("corpus"), list) or not isinstance(
        dataset.get("cases"), list
    ):
        raise ValueError("Evaluation dataset must contain corpus and cases arrays.")
    space_ids: set[str] = set()
    source_ids: set[str] = set()
    chunk_spaces: dict[str, str] = {}
    for space in dataset["corpus"]:
        if not isinstance(space, dict):
            raise ValueError("Each corpus space must be an object.")
        space_id = space.get("id")
        if not isinstance(space_id, str) or not space_id or space_id in space_ids:
            raise ValueError("Knowledge space IDs must be unique non-empty strings.")
        space_ids.add(space_id)
        if not isinstance(space.get("sources"), list):
            raise ValueError(f"Space {space_id!r} must contain a sources array.")
        for source in space["sources"]:
            if not isinstance(source, dict):
                raise ValueError(f"Space {space_id!r} contains an invalid source.")
            source_id = source.get("id")
            if not isinstance(source_id, str) or not source_id or source_id in source_ids:
                raise ValueError("Source IDs must be unique non-empty strings.")
            source_ids.add(source_id)
            if not isinstance(source.get("chunks"), list):
                raise ValueError(f"Source {source_id!r} must contain a chunks array.")
            for chunk in source["chunks"]:
                if not isinstance(chunk, dict):
                    raise ValueError(f"Source {source_id!r} contains an invalid chunk.")
                chunk_id = chunk.get("id")
                if (
                    not isinstance(chunk_id, str)
                    or not chunk_id
                    or chunk_id in chunk_spaces
                ):
                    raise ValueError("Chunk IDs must be unique non-empty strings.")
                if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                    raise ValueError(f"Chunk {chunk_id!r} must contain non-empty text.")
                chunk_spaces[chunk_id] = space_id

    case_ids: set[str] = set()
    for case in dataset["cases"]:
        if not isinstance(case, dict):
            raise ValueError("Each evaluation case must be an object.")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in case_ids:
            raise ValueError("Evaluation case IDs must be unique non-empty strings.")
        case_ids.add(case_id)
        if not isinstance(case.get("split"), str) or not case["split"]:
            raise ValueError(f"Case {case_id!r} must declare a split.")
        if not isinstance(case.get("query"), str):
            raise ValueError(f"Case {case_id!r} must declare a query.")
        selected_spaces = case.get("space_ids")
        if (
            not isinstance(selected_spaces, list)
            or not selected_spaces
            or any(not isinstance(space_id, str) for space_id in selected_spaces)
            or len(selected_spaces) != len(set(selected_spaces))
            or not set(selected_spaces) <= space_ids
        ):
            raise ValueError(f"Case {case_id!r} must select known, unique spaces.")
        relevant_ids = case.get("relevant_chunk_ids")
        if (
            not isinstance(relevant_ids, list)
            or any(not isinstance(chunk_id, str) for chunk_id in relevant_ids)
            or len(relevant_ids) != len(set(relevant_ids))
            or any(
                chunk_id not in chunk_spaces
                or chunk_spaces[chunk_id] not in selected_spaces
                for chunk_id in relevant_ids
            )
        ):
            raise ValueError(
                f"Case {case_id!r} has relevant passages outside its selected spaces."
            )


def populate_corpus(store: KnowledgeStore, dataset: dict[str, Any]) -> None:
    """Build an isolated SQLite corpus using identifiers from the dataset."""
    _validate_dataset(dataset)
    for space in dataset["corpus"]:
        store.create_space(space["name"], space["id"])
    for source in dataset["corpus"]:
        for document in source["sources"]:
            store.add_source(
                source["id"],
                document["title"],
                [chunk["text"] for chunk in document["chunks"]],
                source_id=document["id"],
                chunk_ids=[chunk["id"] for chunk in document["chunks"]],
            )


def evaluate_dataset(
    store: KnowledgeStore,
    dataset: dict[str, Any],
    split: str = "evaluation",
    top_k: int = 3,
) -> dict[str, Any]:
    """Run a split and calculate retrieval, isolation, and abstention metrics."""
    _validate_dataset(dataset)
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    cases = [case for case in dataset["cases"] if case["split"] == split]
    if not cases:
        raise ValueError(f"Dataset has no cases for split {split!r}.")

    results: list[dict[str, Any]] = []
    answerable_recalls: list[float] = []
    answerable_precisions: list[float] = []
    answerable_reciprocal_ranks: list[float] = []
    cross_space_leakage_count = 0
    unanswerable_with_results = 0

    for case in cases:
        expected = case["relevant_chunk_ids"]
        retrieved = store.search(case["query"], case["space_ids"], limit=top_k)
        retrieved_ids = [result.chunk_id for result in retrieved]
        selected_spaces = set(case["space_ids"])
        leakage_count = sum(
            result.space_id not in selected_spaces for result in retrieved
        )
        cross_space_leakage_count += leakage_count

        if expected:
            found = set(retrieved_ids) & set(expected)
            recall = len(found) / len(set(expected))
            precision = len(found) / len(retrieved_ids) if retrieved_ids else 0.0
            first_relevant_rank = next(
                (
                    rank
                    for rank, chunk_id in enumerate(retrieved_ids, start=1)
                    if chunk_id in expected
                ),
                None,
            )
            reciprocal_rank = (
                1 / first_relevant_rank if first_relevant_rank is not None else 0.0
            )
            answerable_recalls.append(recall)
            answerable_precisions.append(precision)
            answerable_reciprocal_ranks.append(reciprocal_rank)
        else:
            recall = None
            precision = None
            reciprocal_rank = None
            if retrieved_ids:
                unanswerable_with_results += 1

        results.append(
            {
                "case_id": case["id"],
                "retrieved_chunk_ids": retrieved_ids,
                "relevant_chunk_ids": expected,
                "recall_at_k": recall,
                "precision_at_k": precision,
                "reciprocal_rank": reciprocal_rank,
                "cross_space_leakage_count": leakage_count,
            }
        )

    return {
        "dataset_version": dataset["version"],
        "split": split,
        "top_k": top_k,
        "case_count": len(cases),
        "answerable_case_count": len(answerable_recalls),
        "unanswerable_case_count": len(cases) - len(answerable_recalls),
        "mean_recall_at_k": _mean(answerable_recalls),
        "mean_precision_at_k": _mean(answerable_precisions),
        "mean_reciprocal_rank": _mean(answerable_reciprocal_ranks),
        "cross_space_leakage_count": cross_space_leakage_count,
        "unanswerable_with_results": unanswerable_with_results,
        "cases": results,
    }


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _git_metadata() -> dict[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parent.parent,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parent.parent,
            ).stdout
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {"code_revision": revision, "working_tree_dirty": dirty}


def _report_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split", default="evaluation")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    try:
        dataset = load_dataset(args.dataset)
        with TemporaryDirectory(prefix="nexa-eval-") as directory:
            store = KnowledgeStore(Path(directory) / "evaluation.sqlite3")
            populate_corpus(store, dataset)
            metrics = evaluate_dataset(store, dataset, args.split, args.top_k)
        report = {
            "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "retrieval": "sqlite-fts5",
            **_git_metadata(),
            **metrics,
        }
        rendered = _report_json(report)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
