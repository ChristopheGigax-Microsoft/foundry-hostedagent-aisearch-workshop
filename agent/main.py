"""LangChain agent hosted on Foundry, querying an existing Azure AI Search index."""

import json
import os

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.search.documents import SearchClient
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_azure_ai.agents.hosting import ResponsesHostServer
from langchain_openai import ChatOpenAI

load_dotenv()

SYSTEM_PROMPT = (
    "You answer questions using the search_index tool. "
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


@tool
def search_index(query: str) -> str:
    """Search the existing index for evidence relevant to a question."""
    content_field = os.environ["AZURE_SEARCH_CONTENT_FIELD"]
    source_field = os.environ["AZURE_SEARCH_SOURCE_FIELD"]
    with SearchClient(
        endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
        index_name=os.environ["AZURE_SEARCH_INDEX_NAME"],
        credential=DefaultAzureCredential(),
    ) as client:
        results = client.search(
            search_text=query,
            search_fields=[content_field],
            select=list(dict.fromkeys([content_field, source_field])),
            top=3,
        )
        documents = []
        for result in results:
            content = result.get(content_field)
            source = result.get(source_field)
            if not isinstance(content, str) or source is None:
                raise ValueError("Search result is missing a retrievable content or source field.")
            documents.append({"source": str(source), "content": content[:2000]})
    return json.dumps(documents, ensure_ascii=False)


def build_agent():
    return create_agent(build_model(), tools=[search_index], system_prompt=SYSTEM_PROMPT)


def main():
    graph = build_agent()
    ResponsesHostServer(graph).run(port=int(os.environ.get("PORT", "8088")))


if __name__ == "__main__":
    main()
