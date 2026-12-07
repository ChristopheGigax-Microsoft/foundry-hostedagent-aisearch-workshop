import json
import os
import unittest
from unittest.mock import MagicMock, patch

from agent import main


class AgentTests(unittest.TestCase):
    def test_build_model_uses_project_endpoint_and_deployment(self):
        project = MagicMock()
        project.get_openai_client.return_value.base_url = "https://example.test/openai/v1/"
        credential = object()
        token_provider = object()
        model = object()
        with (
            patch.dict(
                os.environ,
                {
                    "FOUNDRY_PROJECT_ENDPOINT": "https://example.test/project/",
                    "AZURE_AI_MODEL_DEPLOYMENT_NAME": "chat",
                },
            ),
            patch.object(main, "DefaultAzureCredential", return_value=credential),
            patch.object(main, "AIProjectClient", return_value=project) as client,
            patch.object(main, "get_bearer_token_provider", return_value=token_provider),
            patch.object(main, "ChatOpenAI", return_value=model) as chat,
        ):
            self.assertIs(main.build_model(), model)
        client.assert_called_once_with(endpoint="https://example.test/project", credential=credential)
        chat.assert_called_once_with(
            model="chat",
            base_url="https://example.test/openai/v1/",
            api_key=token_provider,
            use_responses_api=True,
            output_version="responses/v1",
            store=False,
        )

    def test_build_agent_registers_search_tool(self):
        model = object()
        graph = object()
        with (
            patch.object(main, "build_model", return_value=model),
            patch.object(main, "create_agent", return_value=graph) as create,
        ):
            result = main.build_agent()
        self.assertIs(result, graph)
        create.assert_called_once_with(model, tools=[main.search_index], system_prompt=main.SYSTEM_PROMPT)

    def test_search_queries_configured_fields_and_returns_evidence(self):
        credential = object()
        client = MagicMock()
        client.__enter__.return_value = client
        client.search.return_value = [{"body": "x" * 2100, "title": "Policy"}]
        with (
            patch.dict(os.environ, {
                "AZURE_SEARCH_ENDPOINT": "https://search.example.test",
                "AZURE_SEARCH_INDEX_NAME": "docs",
                "AZURE_SEARCH_CONTENT_FIELD": "body",
                "AZURE_SEARCH_SOURCE_FIELD": "title",
            }),
            patch.object(main, "DefaultAzureCredential", return_value=credential),
            patch.object(main, "SearchClient", return_value=client) as factory,
        ):
            result = json.loads(main.search_index.invoke({"query": "policy"}))
        factory.assert_called_once_with(
            endpoint="https://search.example.test", index_name="docs", credential=credential
        )
        client.search.assert_called_once_with(
            search_text="policy", search_fields=["body"], select=["body", "title"], top=3
        )
        self.assertEqual(result, [{"source": "Policy", "content": "x" * 2000}])

    def test_empty_and_invalid_results(self):
        client = MagicMock()
        client.__enter__.return_value = client
        with (
            patch.dict(os.environ, {
                "AZURE_SEARCH_ENDPOINT": "https://search.example.test",
                "AZURE_SEARCH_INDEX_NAME": "docs",
                "AZURE_SEARCH_CONTENT_FIELD": "body",
                "AZURE_SEARCH_SOURCE_FIELD": "title",
            }),
            patch.object(main, "DefaultAzureCredential"),
            patch.object(main, "SearchClient", return_value=client),
        ):
            client.search.return_value = []
            self.assertEqual(json.loads(main.search_index.invoke({"query": "missing"})), [])
            client.search.return_value = [{"body": "text"}]
            with self.assertRaisesRegex(ValueError, "missing a retrievable"):
                main.search_index.invoke({"query": "invalid"})

    def test_search_errors_are_not_hidden(self):
        client = MagicMock()
        client.__enter__.return_value = client
        client.search.side_effect = RuntimeError("Search unavailable")
        with (
            patch.dict(os.environ, {
                "AZURE_SEARCH_ENDPOINT": "https://search.example.test",
                "AZURE_SEARCH_INDEX_NAME": "docs",
                "AZURE_SEARCH_CONTENT_FIELD": "body",
                "AZURE_SEARCH_SOURCE_FIELD": "title",
            }),
            patch.object(main, "DefaultAzureCredential"),
            patch.object(main, "SearchClient", return_value=client),
        ):
            with self.assertRaisesRegex(RuntimeError, "Search unavailable"):
                main.search_index.invoke({"query": "policy"})


if __name__ == "__main__":
    unittest.main()
