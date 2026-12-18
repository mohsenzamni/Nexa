"""Local HTTP workflow tests; no provider credentials or external network needed."""

import base64
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from nexa.agent import AgentService
from nexa.providers import FakeProvider, ProviderConfig, ProviderResponse
from nexa.ingestion import IngestionResult
from nexa.storage import KnowledgeStore
from nexa.web import create_server


class LocalWebApplicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = KnowledgeStore(Path(self.temporary_directory.name) / "app.db")
        self.agent = AgentService(self.store, FakeProvider())
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            store=self.store,
            agent=self.agent,
            config=ProviderConfig(),
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temporary_directory.cleanup()

    def request(self, method, path, body=None, headers=None, timeout=5):
        request_headers = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            request_headers.setdefault("Content-Type", "application/json")
        request = Request(
            self.base_url + path,
            data=data,
            headers=request_headers,
            method=method,
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.status, json.loads(response.read())
        except HTTPError as error:
            return error.code, json.loads(error.read())

    def test_end_to_end_space_ingestion_chat_history_and_source_deletion(self):
        status, created = self.request("POST", "/api/spaces", {"name": "Research"})
        self.assertEqual(status, 201)
        space_id = created["space"]["id"]

        status, imported = self.request(
            "POST",
            f"/api/spaces/{space_id}/sources",
            {
                "kind": "text",
                "title": "Budget notes",
                "text": "Atlas budget is 100 units.",
            },
        )
        self.assertEqual(status, 201)
        source_id = imported["ingestion"]["source_id"]
        status, source_detail = self.request("GET", f"/api/sources/{source_id}")
        self.assertEqual(status, 200)
        self.assertEqual(source_detail["passages"][0]["text"], "Atlas budget is 100 units.")

        status, conversation_data = self.request(
            "POST",
            f"/api/spaces/{space_id}/conversations",
            {"title": "Budget question"},
        )
        conversation_id = conversation_data["conversation"]["id"]
        status, answer = self.request(
            "POST",
            f"/api/conversations/{conversation_id}/messages",
            {"question": "What is the Atlas budget?"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(answer["grounded"])
        self.assertEqual(answer["tool_executions"][0]["tool"], "search_knowledge")
        self.assertEqual(answer["citations"][0]["source_id"], source_id)

        status, history = self.request("GET", f"/api/conversations/{conversation_id}")
        self.assertEqual(status, 200)
        self.assertEqual(len(history["turns"]), 2)
        assistant = history["turns"][1]
        self.assertEqual(assistant["activity"]["tool_executions"][0]["tool"], "search_knowledge")
        self.assertEqual(assistant["activity"]["citations"][0]["text"], "Atlas budget is 100 units.")

        self.assertEqual(self.request("DELETE", f"/api/sources/{source_id}")[0], 200)
        status, deleted_detail = self.request("GET", f"/api/sources/{source_id}")
        self.assertEqual(status, 404)
        _, history_after_delete = self.request("GET", f"/api/conversations/{conversation_id}")
        self.assertEqual(history_after_delete["turns"][1]["activity"]["citations"], [])
        self.assertEqual(
            history_after_delete["turns"][1]["activity"]["deleted_citation_count"], 1
        )

        status, renamed = self.request(
            "PATCH",
            f"/api/spaces/{space_id}",
            {"name": "Renamed research"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(renamed["space"]["name"], "Renamed research")

    def test_upload_and_explicitly_saved_memory_can_be_inspected_and_deleted(self):
        _, created = self.request("POST", "/api/spaces", {"name": "Local"})
        space_id = created["space"]["id"]
        text = b"# Notes\n\nA file passage."
        _, result = self.request(
            "POST",
            f"/api/spaces/{space_id}/sources",
            {
                "kind": "file",
                "filename": "notes.md",
                "content_base64": base64.b64encode(text).decode("ascii"),
            },
        )
        self.assertEqual(result["ingestion"]["source_type"], "markdown")

        status, memory_result = self.request(
            "POST",
            f"/api/spaces/{space_id}/memories",
            {"text": "User confirmed preference: concise summaries."},
        )
        self.assertEqual(status, 201)
        memory_id = memory_result["memory"]["id"]
        _, memories = self.request("GET", f"/api/spaces/{space_id}/memories")
        self.assertEqual(memories["memories"][0]["id"], memory_id)
        status, deleted = self.request(
            "DELETE",
            f"/api/memories/{memory_id}",
            headers={"X-Nexa-Space": space_id},
        )
        self.assertEqual(status, 200)
        self.assertTrue(deleted["deleted"])
        _, memories = self.request("GET", f"/api/spaces/{space_id}/memories")
        self.assertEqual(memories["memories"], [])

    def test_pdf_and_url_uploads_are_searchable_in_a_conversation(self):
        from nexa.ingestion import ingest_text

        _, created = self.request("POST", "/api/spaces", {"name": "Research"})
        space_id = created["space"]["id"]

        def index_pdf(store, selected_space, path, **kwargs):
            return ingest_text(
                store,
                selected_space,
                kwargs["title"],
                "The Atlas policy allows a 30-day return period.",
                source_type="pdf",
                location=kwargs["source_location"],
            )

        def index_url(store, selected_space, url, **kwargs):
            return ingest_text(
                store,
                selected_space,
                "Atlas policy web page",
                "The Atlas policy covers returns within 30 days.",
                source_type="url",
                location=url,
            )

        with patch("nexa.web.ingest_file", side_effect=index_pdf), patch(
            "nexa.web.ingest_url", side_effect=index_url
        ):
            status, pdf_result = self.request(
                "POST",
                f"/api/spaces/{space_id}/sources",
                {
                    "kind": "file",
                    "filename": "policy.pdf",
                    "content_base64": base64.b64encode(b"mocked PDF").decode("ascii"),
                },
            )
            self.assertEqual(status, 201)
            status, url_result = self.request(
                "POST",
                f"/api/spaces/{space_id}/sources",
                {"kind": "url", "url": "https://example.test/atlas-policy"},
            )
            self.assertEqual(status, 201)

        _, conversation_result = self.request(
            "POST",
            f"/api/spaces/{space_id}/conversations",
            {"title": "Atlas policy"},
        )
        conversation_id = conversation_result["conversation"]["id"]
        status, answer = self.request(
            "POST",
            f"/api/conversations/{conversation_id}/messages",
            {"question": "What is the Atlas policy?"},
        )

        self.assertEqual(status, 200)
        self.assertTrue(answer["grounded"])
        self.assertEqual(len(answer["citations"]), 1)
        self.assertIn(
            answer["citations"][0]["source_id"],
            {
                pdf_result["ingestion"]["source_id"],
                url_result["ingestion"]["source_id"],
            },
        )
        _, sources = self.request("GET", f"/api/spaces/{space_id}/sources")
        self.assertEqual(len(sources["sources"]), 2)

    def test_upload_accepts_files_larger_than_five_megabytes(self):
        space_id = self.store.create_space("Large upload")
        file_data = b"x" * (5 * 1024 * 1024 + 1)
        expected = IngestionResult("source-id", "large.txt", 1, "hash", "text", None)
        with patch("nexa.web.ingest_file", return_value=expected) as ingest_file_mock:
            status, response = self.request(
                "POST",
                f"/api/spaces/{space_id}/sources",
                {
                    "kind": "file",
                    "filename": "large.txt",
                    "content_base64": base64.b64encode(file_data).decode("ascii"),
                },
                timeout=30,
            )

        self.assertEqual(status, 201)
        self.assertEqual(response["ingestion"]["source_id"], "source-id")
        self.assertEqual(
            ingest_file_mock.call_args.kwargs["max_bytes"], 25 * 1024 * 1024
        )

    def test_cross_site_state_change_and_non_loopback_bind_are_rejected(self):
        status, response = self.request(
            "POST",
            "/api/spaces",
            {"name": "Blocked"},
            headers={"Origin": "http://attacker.example"},
        )
        self.assertEqual(status, 403)
        self.assertIn("origin", response["error"].lower())
        with self.assertRaisesRegex(ValueError, "loopback"):
            create_server(host="0.0.0.0", port=0, store=self.store, agent=self.agent)
        self.assertEqual(self.store.list_spaces(), [])

    def test_external_provider_consent_is_required_before_persisting_question(self):
        class ExternalProvider:
            requires_consent = True

            def __init__(self):
                self.called = False

            def complete(self, messages, tools, *, timeout=None):
                self.called = True
                return ProviderResponse("should not be called")

        space_id = self.store.create_space("External")
        conversation_id = self.store.create_conversation(space_id)
        provider = ExternalProvider()
        server = create_server(
            host="127.0.0.1",
            port=0,
            store=self.store,
            agent=AgentService(self.store, provider),
            config=ProviderConfig(),
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        old_base_url = self.base_url
        self.base_url = f"http://127.0.0.1:{server.server_port}"
        try:
            status, response = self.request(
                "POST",
                f"/api/conversations/{conversation_id}/messages",
                {"question": "Private question", "provider_consent": False},
            )
            self.assertEqual(status, 403)
            self.assertIn("consent", response["error"].lower())
            self.assertFalse(provider.called)
            self.assertEqual(
                self.store.list_conversation_turns(conversation_id), []
            )
        finally:
            self.base_url = old_base_url
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_static_interface_is_served_with_security_headers(self):
        with urlopen(self.base_url + "/", timeout=5) as response:
            html = response.read().decode("utf-8")
            self.assertIn("Nexa", html)
            self.assertIn("Content-Security-Policy", response.headers)
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")

    def test_invalid_json_and_cross_space_memory_delete_are_rejected(self):
        request = Request(
            self.base_url + "/api/spaces",
            data=b"{not-json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=5):
                pass
        except HTTPError as error:
            self.assertEqual(error.code, 400)
            self.assertIn("valid json", json.loads(error.read())["error"].lower())

        alpha = self.store.create_space("Alpha")
        beta = self.store.create_space("Beta")
        memory_id = self.store.add_memory(
            beta,
            "Beta-only preference",
            provenance_type="user",
        )
        status, response = self.request(
            "DELETE",
            f"/api/memories/{memory_id}",
            headers={"X-Nexa-Space": alpha},
        )
        self.assertEqual(status, 404)
        self.assertIn("selected space", response["error"])


if __name__ == "__main__":
    unittest.main()
