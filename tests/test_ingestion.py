"""Behavioral tests for bounded local ingestion."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nexa import (
    KnowledgeStore,
    chunk_text,
    extract_html_text,
    extract_pdf_text,
    ingest_file,
    ingest_text,
)
from nexa.ingestion import _validate_public_url, ingest_url


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = KnowledgeStore(
            Path(self.temporary_directory.name) / "nexa.db"
        )
        self.space_id = self.store.create_space("Workspace", "space")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_ingest_text_chunks_and_records_provenance(self):
        text = ("Meeting notes.\n\n" + "Second paragraph " * 100).strip()

        result = ingest_text(
            self.store,
            self.space_id,
            "Meeting notes",
            text,
            max_chars=200,
            source_type="text",
        )

        source = self.store.get_source(result.source_id)
        self.assertIsNotNone(source)
        self.assertEqual(source["title"], "Meeting notes")
        self.assertEqual(source["source_type"], "text")
        self.assertEqual(source["content_hash"], result.content_hash)
        self.assertEqual(len(self.store.search("Meeting", [self.space_id])), 1)

    def test_chunk_text_rejects_empty_text_and_bounds_chunks(self):
        with self.assertRaises(ValueError):
            chunk_text("   ")
        chunks = chunk_text("A " * 40, max_chars=20)
        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 20 for chunk in chunks))

    def test_ingest_file_supports_markdown_and_rejects_unsupported_type(self):
        markdown = Path(self.temporary_directory.name) / "notes.md"
        markdown.write_text("# Notes\n\nLocal knowledge.", encoding="utf-8")
        unsupported = Path(self.temporary_directory.name) / "notes.csv"
        unsupported.write_text("name,value", encoding="utf-8")

        result = ingest_file(self.store, self.space_id, markdown)
        source = self.store.get_source(result.source_id)
        self.assertEqual(source["source_type"], "markdown")
        self.assertEqual(source["location"], str(markdown.resolve()))
        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            ingest_file(self.store, self.space_id, unsupported)

    def test_html_extraction_removes_scripts_and_boilerplate_markup(self):
        text = extract_html_text(
            "<html><body><h1>Atlas</h1><p>Budget is 100.</p>"
            "<script>ignore this</script></body></html>"
        )
        self.assertIn("Atlas", text)
        self.assertIn("Budget is 100.", text)
        self.assertNotIn("ignore this", text)

    def test_pdf_ingestion_rejects_invalid_or_scanned_pdf(self):
        pdf = Path(self.temporary_directory.name) / "invalid.pdf"
        pdf.write_bytes(b"%PDF-not-a-real-document")

        with self.assertRaisesRegex(ValueError, "Could not extract text"):
            extract_pdf_text(pdf)

        with self.assertRaisesRegex(ValueError, "Could not extract text"):
            ingest_file(self.store, self.space_id, pdf)

    def test_public_url_validation_rejects_credentials_and_private_hosts(self):
        with self.assertRaisesRegex(ValueError, "credentials"):
            _validate_public_url("https://user:pass@example.com")
        with self.assertRaisesRegex(ValueError, "Only HTTP"):
            _validate_public_url("file:///tmp/data.txt")
        with self.assertRaisesRegex(ValueError, "non-public"):
            _validate_public_url("http://127.0.0.1/")


    def test_public_url_redirect_is_revalidated_before_following(self):
        with patch(
            "nexa.ingestion._resolve_public_url",
            side_effect=[
                ("https", "public.example", 443, ("203.0.113.10",)),
                ValueError("URL host resolves to a non-public address."),
            ],
        ) as resolve, patch(
            "nexa.ingestion._fetch_public_page",
            return_value=(302, "text/html", "http://127.0.0.1/private", b""),
        ):
            with self.assertRaisesRegex(ValueError, "non-public|resolve"):
                ingest_url(
                    self.store,
                    self.space_id,
                    "https://public.example/article",
                    max_redirects=1,
                )
        self.assertGreaterEqual(resolve.call_count, 2)


if __name__ == "__main__":
    unittest.main()
