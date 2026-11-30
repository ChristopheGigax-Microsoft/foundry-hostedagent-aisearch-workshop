import asyncio
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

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

    def test_build_agent_connects_toolbox_and_passes_tools(self):
        tool = MagicMock(name="retrieval_tool")
        tool.name = "knowledge_base___knowledge_base_retrieve"
        toolbox = MagicMock()
        toolbox.aget_tools = AsyncMock(return_value=[tool])
        model = object()
        graph = object()
        with (
            patch.dict(os.environ, {"TOOLBOX_NAME": "workshop-alex"}),
            patch.object(main, "AzureAIProjectToolbox", return_value=toolbox) as factory,
            patch.object(main, "build_model", return_value=model),
            patch.object(main, "create_agent", return_value=graph) as create,
        ):
            result = asyncio.run(main.build_agent())
        self.assertIs(result, graph)
        factory.assert_called_once_with(toolbox_name="workshop-alex")
        create.assert_called_once_with(model, tools=[tool], system_prompt=main.SYSTEM_PROMPT)

    def test_empty_toolbox_fails_instead_of_starting_ungrounded(self):
        toolbox = MagicMock()
        toolbox.aget_tools = AsyncMock(return_value=[])
        with (
            patch.dict(os.environ, {"TOOLBOX_NAME": "empty"}),
            patch.object(main, "AzureAIProjectToolbox", return_value=toolbox),
        ):
            with self.assertRaisesRegex(RuntimeError, "returned no tools"):
                asyncio.run(main.build_agent())


if __name__ == "__main__":
    unittest.main()
