# JanSetu AI (NagrikFlow)

A modular **LangGraph** agent and tool-calling workflow designed for intelligent query routing, Indian government portal discovery, document/guide retrieval, and context-aware citizen assistance.

## Overview

Navigating Indian government portals, schemes, and official forms often requires knowing which ministry or state department handles a given service. **JanSetu AI (NagrikFlow)** uses a stateful LangGraph agent to separate general conversation from government service queries, classify citizen requests into structured service domains, and retrieve matching official portals from a local dataset—with scaffolding in place for downloading and indexing official PDF rulebooks into a FAISS vector store.

## Architecture & Workflow

The agent is built as a compiled `StateGraph` (`workflow = graph.compile(checkpointer=InMemorySaver())`) that routes between an LLM reasoning node (`AI`) and a LangGraph `ToolNode` (`tools`):

```mermaid
flowchart LR
    START(["START"]) --> AI["AI Node (LLM + System Prompt)"]
    AI -->|"tools_condition: tool call"| TOOLS["tools (ToolNode)"]
    TOOLS --> AI
    AI -->|"tools_condition: direct reply"| END(["END"])
```

### Routing Behavior

1. **Non-Government Queries**: If the user asks a general question unrelated to Indian government services, schemes, or documents, the `AI` node responds directly in plain text without invoking any tools.
2. **Domain Classification (`Find_Predifined_Category`)**: For Indian government service queries, the agent invokes `Find_Predifined_Category(query)`, which uses structured output (`Pydantic` schema `llm_resp2`) to map the request to one of 11 predefined `CategoryType` domains (or `'none'`).
3. **Portal Lookup (`search_inDB`)**: When a valid category is returned, the agent calls `search_inDB(category)` to filter the local portals CSV by `type == category` and returns the relevant portal name and URL.
4. **Multi-Turn Memory**: Conversation history is tracked per `thread_id` via `InMemorySaver` (e.g., `config = {"configurable": {"thread_id": "user-1"}}`).

## Supported Service Categories

The classifier and built-in `GOVERNMENT_PORTALS` reference cover 11 Indian government service domains:

| Category Key | Example Portals Covered |
| :--- | :--- |
| `identity_documents` | UIDAI (Aadhaar), DigiLocker, Passport Seva |
| `tax_finance` | Income Tax Portal, GST Portal |
| `education` | Education portals and UGC guidelines |
| `employment_social_security` | EPFO |
| `transport` | Parivahan Sewa, Sarathi, VAHAN, eChallan |
| `agriculture_welfare` | PM-KISAN |
| `health_welfare` | Ayushman Bharat (PM-JAY) |
| `grievance_legal` | CPGRAMS, RTI Online |
| `business_registration` | MCA, Udyam Registration |
| `maharashtra_state_services` | MahaDBT, Aaple Sarkar, Maharashtra Bhulekh |
| `general_services` | UMANG, MyGov |

## Repository Structure

```text
JanSetu-AI-or-NagrikFlow-/
└── pright.ipynb    # Core LangGraph workflow, tools, schemas, and test invocations (Python 3.11)
```

## Tech Stack

- **Agent Orchestration**: LangGraph (`StateGraph`, `ToolNode`, `tools_condition`, `InMemorySaver`)
- **LLM & Integrations**: LangChain (`langchain-openai`, `langchain-core`, `langchain-community`), with commented-out support for `langchain-ollama` (`qwen3-vl:4b`) and `langchain-openrouter`
- **Data & Validation**: Pydantic (`BaseModel`, `Field`), pandas, requests, python-dotenv
- **Document & Vector DB Scaffolding (WIP)**: `PyPDFLoader`, `FAISS`, `SqliteStore`

## Getting Started

### Prerequisites

- Python **3.11+**
- Jupyter Notebook or VS Code with the Jupyter extension
- An OpenAI API key (or an OpenRouter key / local Ollama setup if you switch to the alternative model cells)

### Installation

1. **Clone the repository**

```bash
git clone [https://github.com/rohanrepo123/JanSetu-AI-or-NagrikFlow-.git](https://github.com/rohanrepo123/JanSetu-AI-or-NagrikFlow-.git)
cd JanSetu-AI-or-NagrikFlow-
```

2. **Create and activate a virtual environment**

```bash
python -m venv venv311
# Windows
venv311\Scripts\activate
# macOS / Linux
source venv311/bin/activate
```

3. **Install dependencies**

```bash
pip install langgraph langchain-openai langchain-core langchain-community langchain-ollama langchain-openrouter pydantic pandas requests python-dotenv pypdf faiss-cpu ipykernel
```

### Environment Configuration

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
LANGSMITH_TRACING=false
LANGCHAIN_TRACING_V2=false
```

### Portal Dataset Setup

`search_inDB` reads a local CSV file (currently hardcoded to `D:\india_government_portals (1).csv` in `pright.ipynb`, which is not committed to the repository). Prepare a CSV with at least the following columns:

| Column | Description |
| :--- | :--- |
| `id` | Unique row identifier |
| `government_portal` | Display name of the government portal |
| `url` | Official portal URL |
| `type` | Category key matching one of the 11 `CategoryType` values above |

Update the `path` variable in `search_inDB` (and `save_path` if testing `download_pdf`) to point to your local file paths.

### Running the Notebook

Open `pright.ipynb` in Jupyter or VS Code and run the cells sequentially. Example test queries included in the notebook:

- **Government service routing**: `"I want to get my driving license"` classifies into `transport` and returns Parivahan / Sarathi portal links (`parivahan.gov.in`, `sarathi.parivahan.gov.in`).
- **General conversation bypass**: `"Have you seen Avengers infinity wars"` responds directly without calling tools.
- **Multi-turn follow-up**: `"Can you tell me about it?"` continues the thread using the same `thread_id`.
- **PDF download utility**: `download_pdf(url, save_path=...)` downloads official PDFs (tested with UGC MOOCs guidelines and UIDAI Form 1) while enforcing a browser `User-Agent`, timeout, 25 MB size cap, and `%PDF-` header validation.

## Current Status & Known Limitations

This repository is an active prototype (`pright.ipynb`). Keep the following notes in mind before running it:

- **Model Name**: The notebook initializes `ChatOpenAI` with `model="gpt-6-luna"`. Update this to a model name supported by your API key (or uncomment `ChatOllama` / `ChatOpenRouter`).
- **Local File Paths**: The portal CSV path (`D:\india_government_portals (1).csv`) and sample PDF output path (`D:\pdfs\uidai_form_1.pdf`) are hardcoded to local Windows paths and are not bundled in the repo.
- **PDF & Vector Store Pipeline (In Progress)**: `PyPDFLoader`, `FAISS`, and `SqliteStore` are imported, and `get_related_pdf` is scaffolded as a `@tool`, but it is not yet bound to `tools`, `add_to_vector_db` is not yet implemented, and Cell 9 has a stray `AI` token after the docstring as well as a redefined `download_pdf` that omits saving to `save_path`.
- **State Loop Behavior**: The `AI` node appends `state["query"]` as a `HumanMessage` alongside `state["messages"]` on each pass through the node.

## Roadmap

- Wire `get_related_pdf` into the active `ToolNode` and implement `add_to_vector_db` with `PyPDFLoader` and `FAISS` for rulebook/form RAG.
- Migrate conversation persistence from `InMemorySaver` to `SqliteStore` / SQLite checkpointing.
- Add `requirements.txt`, `.env.example`, and a sanitized sample portals CSV to the repository.
- Refactor `pright.ipynb` into modular Python source files and a CLI or web interface.

## Author

Built by **Rohan Kumar** ([rohanrepo123](https://github.com/rohanrepo123/JanSetu-AI-or-NagrikFlow-)).
