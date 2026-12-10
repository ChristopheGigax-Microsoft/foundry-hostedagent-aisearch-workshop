---
published: true
type: workshop
title: Build a Python hosted agent with LangChain and Azure AI Search
short_title: LangChain hosted agent
description: Build a LangChain agent, connect it to an existing Azure AI Search index, deploy it to Microsoft Foundry, and explore observability and evaluations.
level: intermediate
authors:
  - Christophe Gigax
contacts:
  - "@ChristopheGigax-Microsoft"
duration_minutes: 60
tags: python, langchain, microsoft foundry, hosted agent, azure ai search, evaluation
audience: developers
---

# Build a Python hosted agent with LangChain and Azure AI Search

Your organization has useful information in its documents. How can an AI agent
find the right evidence and use it to answer a question?

In this hands-on workshop, you will build that agent from the ground up in
Python. Starting with a model call, you will give the agent a tool to retrieve
information from an existing Azure AI Search index, then deploy your code
to Microsoft Foundry as a hosted agent.

## What you will learn

- Turn a model call into a **LangChain agent** that can choose and use tools.
- Give your agent a **Python tool** that queries an existing search index.
- Add the Foundry integration needed to host your Python agent.
- Deploy and test a response against the index and its sources.
- Explore **traces**, create a custom evaluator, and configure continuous
  evaluation as follow-up exercises.

You will work with an existing Foundry project, model deployment and search
index. The focus is on building and running the agent, not provisioning those
shared resources.

## What you will build

`Question → LangChain agent → Python search tool → existing Azure AI Search index`

The model decides when to call the tool. The tool performs a simple text search
and returns matching excerpts and source identifiers. This is not Foundry IQ
agentic retrieval; it does not require a knowledge base or an MCP server.

By the end, you will have built a Python agent and deployed it to Foundry, ready
to test its answers against your own index. You will also see how
observability and evaluations can help you understand and assess its behavior.

## Plan your session

The workshop is designed for **one hour**. Prioritize a deployed agent that
retrieves and answers; deployment and role propagation can take time. If needed,
complete tracing and both evaluation exercises afterward. Configuring a
continuous evaluation rule and observing its first result are separate steps.

Some capabilities are preview and can change. Check the
[hosted agents documentation](https://learn.microsoft.com/en-us/azure/foundry/agents/concepts/hosted-agents)
and [Azure AI Search documentation](https://learn.microsoft.com/en-us/azure/search/search-what-is-azure-search)
for current availability.

---

## Participant prerequisites

- [VS Code](https://code.visualstudio.com/) with the Python extension.
- Python **3.13**, Git, [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli)
  and [Azure Developer CLI](https://learn.microsoft.com/azure/developer/azure-developer-cli/install-azd).
  Install the current [Foundry Dev Pack](https://learn.microsoft.com/azure/foundry/how-to/develop/install-cli-sdk)
  or its Foundry extension bundle before the session. The source deployment
  runtime below is Python 3.13.
- A fresh repository or local folder, the project **resource ID** and **project
  endpoint**, and the existing chat deployment name.
- An existing Azure AI Search service and populated, accessible index with a
  searchable and retrievable text field and a retrievable source identifier.
  You will locate the service, index and fields in step 3.
- Permission to use the model, create and invoke an agent. See the
  [hosted agent permissions reference](https://learn.microsoft.com/en-us/azure/foundry/agents/concepts/hosted-agent-permissions).
  An administrator must be able to grant the deployed agent identity **Search
  Index Data Reader** on the approved Search scope. Your local identity also
  needs read access to run the optional local search test. The Search service
  must allow Microsoft Entra authentication (API access control set to
  *Role-based access control* or *Both*), and role assignments can take a few
  minutes to propagate: a `Forbidden` search error right after granting access
  usually resolves on its own.
- An approved question with an expected answer and source, and an unrelated
  question the index cannot answer. Do not add customer documents or
  sensitive material to this exercise. Outputs are not legal advice.
- For the follow-up exercises: a connected Application Insights resource,
  trace-read permissions, a judge model and evaluation permissions. The project
  identity needs **Foundry User** for evaluation rules. Check availability,
  costs, and permission to collect traces, which can contain sensitive content.
- A unique short suffix you choose, such as `alex42`. Use it
  in your environment, agent and evaluation names. Never
  reuse another participant's name: an agent deployment can create a new version
  of an existing agent with that name.

In the VS Code terminal, check `python --version`, `az --version`, and
`azd version`. Sign in with `az login` and `azd auth login`, using the tenant
and subscription for your project. These commands open an
authentication flow; do not paste tokens into source files.

Open your fresh folder in VS Code and create an `agent` folder inside it. Create
`agent/requirements.txt` with:

```text
azure-ai-projects>=2.3.0,<3
azure-identity>=1.24,<2
azure-search-documents>=11.5,<12
langchain>=1,<2
langchain-openai>=1,<2
langchain-azure-ai[hosting]>=1.4,<2
python-dotenv>=1,<2
```

Create `agent/.env` with:

```text
FOUNDRY_PROJECT_ENDPOINT=https://YOUR-RESOURCE.services.ai.azure.com/api/projects/YOUR-PROJECT
AZURE_AI_MODEL_DEPLOYMENT_NAME=YOUR-EXISTING-CHAT-DEPLOYMENT
AZURE_SEARCH_ENDPOINT=https://YOUR-SEARCH-SERVICE.search.windows.net
AZURE_SEARCH_INDEX_NAME=YOUR-EXISTING-INDEX
AZURE_SEARCH_CONTENT_FIELD=YOUR-SEARCHABLE-CONTENT-FIELD
AZURE_SEARCH_SOURCE_FIELD=YOUR-RETRIEVABLE-SOURCE-FIELD
```

If using Git, create a `.gitignore` in the root and add `.venv/`, `.azure/`
and `agent/.env` on separate lines. In the terminal:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r agent\requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` and install with
`python -m pip install -r agent/requirements.txt`. Select the `.venv` interpreter in VS Code.
Edit `agent/.env`: set `FOUNDRY_PROJECT_ENDPOINT` to the project endpoint,
`AZURE_AI_MODEL_DEPLOYMENT_NAME` to the existing model deployment name. Leave
the Search values as placeholders until step 3. Do not put keys or credentials
in this file.

For predictable local authentication, you can add this optional line to
`agent/.env`:

```text
AZURE_TOKEN_CREDENTIALS=AzureCliCredential
```

With `azure-identity` 1.24 or later, this makes `DefaultAzureCredential` use
only the account signed in with `az login`. That account needs access to the
model and, for the local Search test, the index. Without it, the credential
chain may select another available identity. An existing terminal environment
variable takes precedence over the value in `.env`.

This setting is **local only**: do not add it to the agent's `azure.yaml` or
azd environment. The hosted agent needs `ManagedIdentityCredential` in the
default chain to obtain its own identity. Keep `.env` excluded from the
deployment package as described in step 3. If you set the variable in your
terminal, unset it before deployment or a hosted-like local run: in PowerShell,
use `Remove-Item Env:AZURE_TOKEN_CREDENTIALS`; in Bash, use
`unset AZURE_TOKEN_CREDENTIALS`.

---

# 1. Call a model from Python

In VS Code, create `agent/step1_model.py`:

```python
import os

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
credential = DefaultAzureCredential()
project = AIProjectClient(
    endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
    credential=credential,
)
model = ChatOpenAI(
    model=os.environ["AZURE_AI_MODEL_DEPLOYMENT_NAME"],
    base_url=str(project.get_openai_client().base_url),
    api_key=get_bearer_token_provider(credential, "https://ai.azure.com/.default"),
    use_responses_api=True,
    output_version="responses/v1",
    store=False,
)
if __name__ == "__main__":
    print(model.invoke("Say hello in one short sentence.").content)
```

Run it from the folder root: `python agent/step1_model.py`.
You should receive a short answer. This is a model call, not yet an agent.
The deployment name identifies a model **already deployed** in your project.
If authentication fails, check your signed-in account and project access.

---

# 2. Add an agent and a simple tool

Create `agent/step2_agent.py`. This intentionally uses a local demonstration
tool before connecting Azure AI Search:

```python
from langchain.agents import create_agent
from langchain_core.tools import tool

from step1_model import model


@tool
def workshop_status() -> str:
    """Return the status of the workshop environment."""
    return "The workshop environment is ready."


agent = create_agent(
    model,
    tools=[workshop_status],
    system_prompt="Use the workshop_status tool when asked about the environment.",
)
result = agent.invoke(
    {"messages": [("user", "What is the workshop environment status?")]}
)
for message in result["messages"]:
    print(message.type, message.content)
```

Run `python agent/step2_agent.py`. Find the tool message and the final answer.

The model chooses a tool; the agent executes it and passes the result back to
the model. The real retrieval tool will replace this toy tool. Do not interpret
the toy tool as a Foundry-managed tool.

---

# 3. Configure the existing search index

## Initialize against the existing project

Create an empty `agent/main.py` for the deployment entry point; you will fill it
in step 4. Run the following from the folder root after replacing the three
placeholders. Use your own suffix in the agent name and the project **resource ID**,
not the project endpoint.

```powershell
azd ai agent init --no-prompt --src ./agent `
  --project-id "<PROJECT_RESOURCE_ID>" `
  --agent-name "workshop-agent-<SUFFIX>" `
  --model-deployment "<EXISTING_MODEL_DEPLOYMENT>" `
  --deploy-mode code --runtime python_3_13 `
  --entry-point main.py --protocol responses
```

For Bash, replace each PowerShell backtick with a backslash. Initialization
creates local configuration; it may ask before overwriting an existing definition.
**Do not use `--force`** or reuse a participant's existing agent. Inspect the
generated `azure.yaml` before proceeding. If initialization reports a conflict,
stop and resolve it rather than overwrite existing files.
Check the generated `.agentignore` in the agent source folder excludes `.env`,
`.venv/` and the temporary exercise files from the source upload; add those
patterns if needed. Never include credentials in a deployment package.

Verify that the generated configuration selects the existing project and model
and describes a hosted Python agent with the Responses protocol. The
configuration must not request new shared resources. Set these environment
values in the agent service's `env:` block in `azure.yaml`:

```yaml
env:
  PYTHONNOUSERSITE: "1"
  AZURE_AI_MODEL_DEPLOYMENT_NAME: ${AZURE_AI_MODEL_DEPLOYMENT_NAME}
  AZURE_SEARCH_ENDPOINT: ${AZURE_SEARCH_ENDPOINT}
  AZURE_SEARCH_INDEX_NAME: ${AZURE_SEARCH_INDEX_NAME}
  AZURE_SEARCH_CONTENT_FIELD: ${AZURE_SEARCH_CONTENT_FIELD}
  AZURE_SEARCH_SOURCE_FIELD: ${AZURE_SEARCH_SOURCE_FIELD}
```

Keep any other required generated settings. Ensure the `responses` protocol is
version `2.0.0` to support the agent identity context. Save values to this
participant's azd environment:

```powershell
azd env set AZURE_AI_MODEL_DEPLOYMENT_NAME "<EXISTING_MODEL_DEPLOYMENT>"
```

## Find your index and fields

1. In the Azure portal, open your existing Azure AI Search service. Copy its
   **URL** from the **Overview** page, for example
   `https://my-search.search.windows.net`.
2. Select **Search management → Indexes** and open the existing index. Note its
   name and inspect the **Fields** or JSON definition.
3. Choose a populated `Edm.String` field marked **searchable** and
   **retrievable** for the document text, and a populated **retrievable** field
   for a source title, URL or document identifier. If the schema or data is
   unclear, consult the index owner. Do not modify the shared index.
4. Optionally use **Search explorer** with a known question to inspect results
   and confirm the chosen fields. Portal access may require additional
   permissions beyond those required to query an index.

Replace the four Search placeholders in `agent/.env` with these values. Then
save the same values to your azd environment for deployment:

```powershell
azd env set AZURE_SEARCH_ENDPOINT "<SEARCH_SERVICE_URL>"
azd env set AZURE_SEARCH_INDEX_NAME "<INDEX_NAME>"
azd env set AZURE_SEARCH_CONTENT_FIELD "<CONTENT_FIELD>"
azd env set AZURE_SEARCH_SOURCE_FIELD "<SOURCE_FIELD>"
```

This exercise queries the existing index using Microsoft Entra ID; it does not
create or change the index. See [index management](https://learn.microsoft.com/en-us/azure/search/search-how-to-manage-index)
and [role-based Search access](https://learn.microsoft.com/en-us/azure/search/search-security-rbac-client-code).

---

# 4. Add Foundry hosting

Open the `agent/main.py` file you created earlier and build it from the following
pieces in order. The workshop repository's `agent/main.py` is an optional
reference solution if you get stuck.

## Imports and model

Start with the imports and model setup from step 1, now inside a function:

```python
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


def build_model():
    credential = DefaultAzureCredential()
    project = AIProjectClient(
        endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"].rstrip("/"),
        credential=credential,
    )
    return ChatOpenAI(
        model=os.environ["AZURE_AI_MODEL_DEPLOYMENT_NAME"],
        base_url=str(project.get_openai_client().base_url),
        api_key=get_bearer_token_provider(credential, "https://ai.azure.com/.default"),
        use_responses_api=True,
        output_version="responses/v1",
        store=False,
    )
```

This is the Foundry-specific focus:

- `AIProjectClient` supplies the project's model client endpoint.
- `ResponsesHostServer` exposes the graph using the Foundry Responses protocol.
- `DefaultAzureCredential` uses your signed-in identity locally and the
  hosted agent identity when deployed. Each identity needs Search read access.

## Add the search tool and host the agent

Add the following after `build_model()`:

```python
SYSTEM_PROMPT = (
    "You answer questions using the search_index tool. "
    "For questions about the documents, call the tool before answering. "
    "Use only information returned by the tool; if it is insufficient or "
    "the tool fails, say so. Cite source titles or links when the tool "
    "provides them. Never invent sources or citations."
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


if __name__ == "__main__":
    graph = build_agent()
    ResponsesHostServer(graph).run(port=int(os.environ.get("PORT", "8088")))
```

The tool returns at most three matches and limits each excerpt to 2,000
characters. An empty list means no documents matched; errors are not hidden.
Keyword search may return irrelevant or no results, and it does not provide
Foundry IQ query planning or vector retrieval.

Optionally test just the search tool locally, replacing the question with an
approved one. Your signed-in identity needs Search read access:

```powershell
python -c "from agent.main import search_index; print(search_index.invoke({'query': 'YOUR IN-SCOPE QUESTION'}))"
```

Check that the result contains useful excerpts and source identifiers. A local
test does not establish that the deployed agent identity can access Search.

---

# 5. Deploy and test

Confirm that `azure.yaml` has your unique agent name, the **existing** project
and model, Python 3.13, the Responses protocol and the environment settings
from step 3. Do not run `azd down` in a shared project. Initialization or
provisioning can create resources when the manifest asks for them: inspect
the manifest and do not provision unintended resources. If the generated
configuration requires provisioning, follow your organization's approved
existing-project procedure before deploying.

```powershell
azd deploy
```

In Foundry, open **Build → Agents → your agent** and inspect the deployed
version, status and identity. The Python tool runs inside the hosted agent; it
is not necessarily listed as a portal-native tool.

Foundry creates an agent blueprint and an instance identity, visible in the
Microsoft Entra admin center under **Entra ID → Agents**. The blueprint defines
and governs the agent identity; the instance identity represents the agent
when it accesses resources. For this direct Search call, use the **instance
identity**, not the blueprint. You can also find its principal ID with
`azd ai agent show`. Older agents may use a shared project identity instead.

Ask an administrator to open the Search service in the Azure portal, select
**Access control (IAM) → Add → Add role assignment**, and assign **Search Index
Data Reader** to the agent's instance identity. Use the approved Search scope;
an index-level assignment is also possible. Confirm that Search allows Entra
authentication, and wait for the role assignment to propagate. Then invoke
the deployed agent in the playground or from the terminal:

```powershell
azd ai agent invoke "<YOUR IN-SCOPE QUESTION>"
```

Check all of these:

1. The request completed and used the `search_index` tool.
2. The answer agrees with the expected source. Where the tool returns source
   identifiers, titles or links, check the answer's citations against them.
3. Ask the unrelated question. The agent should acknowledge insufficient
   evidence rather than invent a source.

LLMs are nondeterministic; these are acceptance checks, not guarantees. If
the tool fails or results are not visible, inspect the agent logs and traces.
Check the Search endpoint, index and field names, model deployment, agent
identity, role scope and propagation. A `403` can be an
authorization issue; do not repeatedly add roles without diagnosis.

---

# 6. Observe the agent

This and the remaining sections can be completed after the session.

1. In Foundry, open **Build → Agents → Traces**, or the agent's monitoring
   view. Select the interaction you just ran.
2. Inspect duration, errors, model operations and tool activity. Expand the
   relevant spans when present. Server-side tracing requires Application
   Insights connected to the project and permission to read it.
3. Compare a successful retrieval with an out-of-scope request. The precise
   detail of framework and tool spans depends on instrumentation; if the tool
   span is missing, follow the [tracing guide](https://learn.microsoft.com/en-us/azure/foundry/observability/how-to/trace-agent-setup)
   before claiming it was captured.

Traces can contain prompts and retrieved content. Follow customer retention,
access and data-handling rules. Telemetry can take time to appear.

---

# 7. Create and run a custom evaluation

In VS Code, save a small file named `evaluation.jsonl` with customer-approved
questions, replacing these placeholders:

```jsonl
{"query":"<in-scope question whose answer is in the index>"}
{"query":"<out-of-scope question>"}
```

In Foundry, open **Improve → Evaluations → Evaluator catalog → Create
evaluator**. Set a unique name such as `evidence-alex42`, select type
**Rubric**, category **Quality**, and scoring method **Numeric**. Turn on
**Auto-generate rubric**, select a supported judge model and your agent, and
enter a prompt such as:

> Evidence discipline: Does the answer stay within the retrieved evidence,
> acknowledge missing evidence and avoid inventing sources? Give a low score
> for unsupported claims and a high score for a clearly supported answer or
> an appropriate refusal when the evidence is insufficient.

Create the evaluator, wait for generation and review its dimensions.
Return to **Improve → Evaluations** and create an evaluation targeting your
agent. Select or upload `evaluation.jsonl` as the dataset, map its `query`
field to the agent input, select your judge deployment and the new rubric in
the **Custom** evaluator catalog, and review the evaluator's input mappings.
Submit the run, then inspect individual scores and explanations. For reliable
evidence scoring, confirm which
retrieved context or trace fields are actually available to the evaluator; a
judge that sees only the answer cannot prove that a citation is correct.
Review false positives manually rather than treating a score as legal fact.
The [agent evaluation guide](https://learn.microsoft.com/en-us/azure/foundry/observability/how-to/evaluate-agent)
describes the dataset and evaluator requirements. Rubric and other custom
evaluator types have different availability and preview status.

---

# 8. Configure continuous evaluation

Continuous evaluation scores agent responses as they complete; it is not the
agent judging itself. In your agent's **Monitor** tab, open the settings gear,
select **Recurring evaluations → Create recurring evaluation**, and configure
a continuous evaluation for **your agent**. Choose an available evaluator
and judge model, review scope and limits, and enable the rule. Use the custom
rubric from the previous exercise only if it is available for this rule and its
required fields are supplied; otherwise use a supported built-in evaluator.

Send a new in-scope question to the agent. Then check **Improve → Evaluations**
or the agent's **Monitor** charts for a completed run and score. If the rule is
enabled but no completed run appears, report that the rule is configured,
not that evaluation has succeeded. Check the project's managed identity role,
judge deployment, traffic, sampling/rate limits and provisioning status.

See [continuous and scheduled evaluation](https://learn.microsoft.com/en-us/azure/foundry/observability/how-to/continuous-scheduled-evaluation)
for the current portal workflow and prerequisites. Evaluation and model calls
can incur charges; pause or delete only your own rule when instructed.

## Clean up

Follow the customer's retention policy. With the appropriate approval, delete
only the agent and evaluation artifacts bearing **your** suffix. Do not delete
the shared project, model, search service or index. Never run a blanket teardown
against the shared environment.
