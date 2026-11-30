"""LangChain agent hosted on Foundry, with tools loaded from a Foundry toolbox."""

import asyncio
import os

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_azure_ai.agents.hosting import ResponsesHostServer
from langchain_azure_ai.tools import AzureAIProjectToolbox
from langchain_openai import ChatOpenAI

load_dotenv()

SYSTEM_PROMPT = (
    "You answer questions using the knowledge base tool. "
    "For questions about the documents, call the tool before answering. "
    "Use only information returned by the tool; if it is insufficient or "
    "the tool fails, say so. Cite source titles or links when the tool "
    "provides them. Never invent sources or citations."
)


def build_model():
    credential = DefaultAzureCredential()
    project = AIProjectClient(
        endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"].rstrip("/"),
        credential=credential,
    )
    token_provider = get_bearer_token_provider(
        credential, "https://ai.azure.com/.default"
    )
    return ChatOpenAI(
        model=os.environ["AZURE_AI_MODEL_DEPLOYMENT_NAME"],
        base_url=str(project.get_openai_client().base_url),
        api_key=token_provider,
        use_responses_api=True,
        output_version="responses/v1",
        store=False,
    )


async def build_agent():
    toolbox = AzureAIProjectToolbox(toolbox_name=os.environ["TOOLBOX_NAME"])
    tools = await toolbox.aget_tools()
    if not tools:
        raise RuntimeError("The toolbox returned no tools. Check its configuration.")
    print("Loaded toolbox tools:", ", ".join(tool.name for tool in tools), flush=True)
    return create_agent(build_model(), tools=tools, system_prompt=SYSTEM_PROMPT)


def main():
    graph = asyncio.run(build_agent())
    ResponsesHostServer(graph).run(port=int(os.environ.get("PORT", "8088")))


if __name__ == "__main__":
    main()
