# 📘 LangGraph RAG Agent: Comprehensive Project Documentation & Line-by-Line Code Breakdown

---

## 1. Project Overview (In Simple Words)

### What is this project?
Imagine you have lots of documents (PDFs, text files, or markdown notes) and you want an intelligent assistant to read them and answer your questions accurately. 

This project is a **Production-Ready Retrieval-Augmented Generation (RAG) AI Agent**. It does far more than just chat:
1. **Reads Your Documents**: You upload files into a sleek web interface. The app splits them into digestible pieces, turns them into mathematical numbers (embeddings), and stores them in a search index (vector database).
2. **Thinks Before Answering (Agentic Decision Making)**: When you ask a question, the AI decides:
   - *Should I look inside the uploaded documents?*
   - *Is the question about general knowledge, the weather, or current events? If so, search the internet using live web search!*
   - *Is this just a greeting or basic math? If so, answer immediately without searching!*
3. **Accurately Cites Sources**: When answering from documents, it gives the exact filename and page number. If searching the web, it clearly tells you the answer came from the internet, not your document.
4. **Enterprise Guardrails & Privacy**:
   - Automatically hides sensitive personal information (emails, phone numbers, credit card numbers, IBANs, crypto addresses) before passing text to the LLM or analytics.
   - Blocks prompt injection attacks (attempts by malicious users to trick the AI or extract internal instructions) and harmful requests.
5. **Full Production Observability & Testing**:
   - Traces every token, cost, latency, and tool call in real-time using **Langfuse**.
   - Evaluates answer quality (faithfulness, hallucination detection, relevance) using **DeepEval**.
   - Serves document knowledge to developer tools like Claude Code via the **Model Context Protocol (MCP)**.
   - Deploys as a self-contained container on **AWS ECS Fargate** using **Terraform** Infrastructure-as-Code.

---

## 2. Architecture & Data Flow Diagram

```
                      ┌────────────────────────────────────────┐
                      │          User in Chainlit UI           │
                      └────────────────────────────────────────┘
                                    │ Upload File / Ask Question
                                    ▼
                      ┌────────────────────────────────────────┐
                      │          Document Ingestion            │
                      │  - PyPDF / Text / Markdown Loader      │
                      │  - Recursive Character Text Splitter   │
                      │  - HuggingFace Embeddings              │
                      │  - In-Memory Chroma VectorStore        │
                      └────────────────────────────────────────┘
                                    │
                                    ▼
       ┌─────────────────────────────────────────────────────────────────┐
       │                 LangGraph StateGraph Workflow                   │
       │                                                                 │
       │  ┌───────────────────────────────────────────────────────────┐  │
       │  │                   1. input_guard Node                     │  │
       │  │  - Microsoft Presidio: Masks PII (Emails, Phone, Cards)   │  │
       │  │  - Gemini 2.5 Flash Lite: Classifies prompt injection/harm│  │
       │  └───────────────────────────────────────────────────────────┘  │
       │                  │                                │             │
       │          [Unsafe Request]                  [Safe Request]       │
       │                  ▼                                │             │
       │          ┌──────────────┐                         ▼             │
       │          │   End Run    │         ┌──────────────────────────┐  │
       │          │ (Blocked Msg)│         │     2. call_llm Node     │  │
       │          └──────────────┘         │   Gemini 2.5 Flash       │  │
       │                                   │   (Tools Bound)          │  │
       │                                   └──────────────────────────┘  │
       │                                       │                   ▲     │
       │                             Needs Info│                   │Done │
       │                                       ▼                   │     │
       │                         ┌─────────────────────────────┐   │     │
       │                         │       3. tools Node         │───┘     │
       │                         │ - search_documents (Chroma) │         │
       │                         │ - web_search_fallback       │         │
       │                         │   (Tavily API)              │         │
       │                         └─────────────────────────────┘         │
       └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                      ┌────────────────────────────────────────┐
                      │       Token-by-Token Streaming         │
                      │       & Langfuse Tracing               │
                      └────────────────────────────────────────┘
```

---

## 3. Technologies & Tools Used (And Their Importance)

| Technology / Tool | Category | What It Does & Why It Is Important |
| :--- | :--- | :--- |
| **Python 3.13 & `uv`** | Runtime & Package Manager | `uv` is an ultra-fast Python package installer and resolver written in Rust. It replaces `pip`, `poetry`, and `virtualenv`, speeding up dependency installs in Docker and CI by 10x-50x. |
| **LangGraph** | AI Agent Orchestration | Unlike linear chains, real AI agents need loops, decision cycles, and state persistence. LangGraph represents the agent as a graph of nodes and conditional edges (e.g., input guard -> LLM -> tool execution -> back to LLM -> finish). |
| **LiteLLM (`ChatLiteLLM`)** | Multi-Provider LLM Gateway | Standardizes API calls across 100+ LLMs (Gemini, OpenAI, Anthropic, Ollama). If you want to switch from Google Gemini to Claude or OpenAI, you change one string without rewriting code. It also normalizes token usage, streaming, and error handling. |
| **Google Gemini 3.8 Flash & 3.5 Flash Lite** | Large Language Models | - **Gemini 3.8 Flash**: Main agent brain. Ultra-fast, low latency, large context window, strong reasoning, and native tool-calling capabilities.<br>- **Gemini 3.5 Flash Lite**: Cheap and fast model used for safety classification (guardrails) and LLM-as-a-judge evals. |
| **Chainlit** | Conversational Web UI | Purpose-built UI for conversational AI applications. Out of the box, it provides real-time token streaming, session state management, file drag-and-drop upload, settings dropdowns, and collapsible execution steps. |
| **ChromaDB** | Vector Database | Stores document chunks alongside their mathematical vector embeddings. It uses HNSW cosine similarity to instantly find the top 5 most relevant document excerpts matching a user's question. |
| **Hugging Face Sentence Transformers (`all-MiniLM-L6-v2`)** | Embedding Model | Runs locally on CPU/GPU to convert text into 384-dimensional dense vectors. Because it runs locally, you don't pay embedding API costs, and document chunks never leave the server for embedding. |
| **Microsoft Presidio & spaCy** | Data Protection & PII Masking | Enterprise privacy tool developed by Microsoft. It detects Personally Identifiable Information (emails, phone numbers, IBANs, credit cards, IP addresses, crypto wallets) using spaCy NLP and regex, replacing them with tokens like `<EMAIL_ADDRESS>` before data reaches external LLMs or logs. |
| **Tavily Search** | Agentic Web Search | A search engine built specifically for AI agents. Rather than returning raw HTML or thousands of ads, Tavily returns clean, summarized, fact-checked snippets ideal for LLM context injection. |
| **FastMCP (Model Context Protocol)** | AI Extensibility / API Standard | Open standard created by Anthropic. Exposes the RAG agent's document search as an HTTP tool so external AI clients (like Claude Code, Cursor, or ChatGPT desktop) can query your knowledge base directly. |
| **Langfuse** | LLM Observability & Monitoring | Open-source LLM engineering platform. Tracks every request trace, latency, token count, cost, tool execution, and session ID. Masks sensitive PII before traces leave your server. |
| **DeepEval** | Automated LLM Evaluation | "Unit testing" for LLMs. Evaluates RAG quality across 4 critical metrics: Correctness, Answer Relevancy, Faithfulness (no hallucinations), and Contextual Precision using an LLM-as-a-judge. |
| **Docker & Dockerfile** | Containerization | Packages the application, Python runtime, system libraries, and pre-downloaded Hugging Face embedding models into a reproducible container that can run on any OS or cloud. |
| **Terraform & AWS ECS Fargate** | Infrastructure-as-Code (IaC) | Automates the creation of AWS cloud resources (ECS container service, Application Load Balancer with sticky sessions, ECR container registry, SSM Parameter Store for secure keys, CloudWatch logs, and AWS Budgets cost alerts). |
| **GitHub Actions & OIDC** | CI/CD Automation | Automatically runs linters (`ruff`), type checking (`pyright`), tests (`pytest`), security audits (`pip-audit`), and builds & deploys the container to AWS without storing permanent AWS access keys (using OpenID Connect). |

---

## 4. Line-by-Line Code Breakdown

Below is the complete, line-by-line explanation of every core module in the repository.

---

### File 1: `config.py`
This file defines global settings and tunable parameters for chunking, models, thresholds, and server ports.

```python
1: CHUNK_SIZE = 500
2: CHUNK_OVERLAP = 50
3: DEFAULT_MODEL = "gemini/gemini-3.8-flash"
4: AVAILABLE_MODELS = {
5:     "Gemini 3.8 Flash": "gemini/gemini-3.8-flash",
6: }
7: GUARD_MODEL = "gemini/gemini-3.5-flash-lite"
8: SIMILARITY_THRESHOLD = 0.2
9: TAVILY_MAX_RESULTS = 5
10: EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
11: KNOWLEDGE_BASE_DIR = "data/chroma"
12: MCP_HOST = "127.0.0.1"
13: MCP_PORT = 8001
```

#### Detailed Line-by-Line Explanation:
- **Line 1 (`CHUNK_SIZE = 500`)**: When a document is uploaded, it is broken down into small pieces called "chunks". Each chunk will be approximately 500 characters long. Small chunks keep the retrieved context focused and prevent distracting the LLM.
- **Line 2 (`CHUNK_OVERLAP = 50`)**: When splitting text, consecutive chunks share 50 characters of overlap. This ensures sentences or thoughts split across borders do not lose context.
- **Line 3 (`DEFAULT_MODEL = "gemini/gemini-3.8-flash"`)**: Sets the primary model used by the agent via LiteLLM syntax (`provider/model_name`).
- **Lines 4–6 (`AVAILABLE_MODELS = ...`)**: A dictionary mapping user-friendly names to LiteLLM model identifiers, shown in the Chainlit settings dropdown.
- **Line 7 (`GUARD_MODEL = "gemini/gemini-3.5-flash-lite"`)**: A smaller, faster, and cheaper model dedicated solely to checking user queries for prompt injections and malicious content.
- **Line 8 (`SIMILARITY_THRESHOLD = 0.2`)**: The minimum cosine relevance score (from 0 to 1) required for a document chunk to be considered relevant. Anything scoring below 0.2 is discarded to prevent hallucinations.
- **Line 9 (`TAVILY_MAX_RESULTS = 5`)**: When falling back to internet search, retrieve at most 5 top web results.
- **Line 10 (`EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"`)**: The lightweight Sentence Transformers model used to convert text strings into numerical vectors.
- **Line 11 (`KNOWLEDGE_BASE_DIR = "data/chroma"`)**: The disk directory where the persistent ChromaDB database is saved for the standalone MCP server.
- **Lines 12–13 (`MCP_HOST = "127.0.0.1"`, `MCP_PORT = 8001`)**: Local IP and port where the FastMCP server listens for incoming HTTP tool calls.

---

### File 2: `agent/agent_state.py`
This file defines what data the LangGraph agent tracks as it moves between nodes.

```python
1: from dataclasses import dataclass
2: from typing import Annotated, TypedDict
3: 
4: from langchain_core.vectorstores import VectorStore
5: from langgraph.graph import add_messages
6: 
7: 
8: class AgentState(TypedDict):
9:     messages: Annotated[list, add_messages]
10:     model: str
11: 
12: 
13: @dataclass
14: class AgentContext:
15:     vectorstore: VectorStore
```

#### Detailed Line-by-Line Explanation:
- **Lines 1–5**: Imports Python data structuring utilities (`dataclass`, `TypedDict`, `Annotated`) along with LangChain's `VectorStore` interface and LangGraph's `add_messages` reducer.
- **Lines 8–10 (`class AgentState(TypedDict)`)**: Defines the mutable state passed through each node of the LangGraph execution graph:
  - `messages`: A list of chat messages (`HumanMessage`, `AIMessage`, `ToolMessage`). Annotated with `add_messages` so that returning a new message appends it to the conversation rather than overwriting existing messages.
  - `model`: A string storing which LLM model the user has selected.
- **Lines 13–15 (`class AgentContext`)**: An immutable context container holding the active `vectorstore` instance. LangGraph passes this cleanly to tools via `ToolRuntime[AgentContext]`, completely separating vector search from UI code.

---

### File 3: `agent/prompts.py`
Contains system prompts that guide LLM reasoning, document upload announcements, and safety rules.

```python
1: from datetime import UTC, datetime
2: from langchain_core.messages import SystemMessage
...
6: def system_prompt() -> SystemMessage:
...
27: def upload_notice(filename: str, summary: str | None = None) -> SystemMessage:
...
43: BLOCKED_MESSAGE = (
44:     "Sorry, I can't help with that request. "
45:     "Please ask a question about your documents or a general topic."
46: )
...
49: def safety_prompt() -> SystemMessage:
```

#### Detailed Line-by-Line Explanation:
- **Lines 6–24 (`system_prompt()`)**: Creates the master instructions given to the agent LLM:
  - Dynamically injects today's date using `datetime.now(UTC)` so the agent knows the current time.
  - Teaches the agent **when to use which tool**:
    - Call `search_documents` if the question relates to an uploaded document.
    - Call `web_search_fallback` if the question is about current events/weather or if document search returns nothing.
    - Call **no tool** for greetings, simple math, or general knowledge.
    - Tells the agent: "When answering from documents, only state facts that appear in search results." This strictly minimizes hallucination.
- **Lines 27–40 (`upload_notice(...)`)**: Injected into message history when a user uploads a file. It informs the agent that a new file was uploaded, provides an executive 3-4 sentence summary of the document, and directs the agent to query `search_documents`.
- **Lines 43–46 (`BLOCKED_MESSAGE`)**: Standard polite refusal returned when the safety guardrail detects prompt injection or harmful queries.
- **Lines 49–62 (`safety_prompt()`)**: Injected into the guardrail LLM (`gemini-3.5-flash-lite`). It specifies that a request is unsafe **only** if it is a prompt injection or harmful/illegal request. It explicitly specifies that normal, off-topic, or math questions are safe.

---

### File 4: `agent/tools.py`
Defines document loading, chunking, vector searching, and Tavily internet search fallback.

```python
1: from chainlit.element import Element
2: from langchain_community.document_loaders import (
3:     PyPDFLoader, TextLoader, UnstructuredMarkdownLoader
4: )
...
18: def get_document_loader(element: Element):
...
30: async def process_document(element: Element, vectorstore: VectorStore) -> str:
...
43: def search_vectorstore(vectorstore: VectorStore, query: str) -> str:
...
61: @tool
62: def search_documents(query: str, runtime: ToolRuntime[AgentContext]) -> str:
...
68: @tool
69: def web_search_fallback(query: str) -> str:
```

#### Detailed Line-by-Line Explanation:
- **Lines 18–27 (`get_document_loader`)**: Inspects the uploaded file (`Element`).
  - If MIME type is `application/pdf`, returns a `PyPDFLoader`.
  - If MIME type is `text/plain`, returns a `TextLoader`.
  - If filename ends in `.md`, returns an `UnstructuredMarkdownLoader`.
  - Otherwise, raises an error for unsupported files.
- **Lines 30–40 (`process_document`)**:
  - Loads all pages using the chosen loader.
  - Tags each page's metadata with `source = element.name` so sources can be tracked.
  - Grabs the text of the first 2 pages (`pages[:2]`) as `intro_text` for automated summary generation.
  - Splits documents into chunks using `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)`.
  - Ingests the chunks into the Chroma `vectorstore`.
- **Lines 43–59 (`search_vectorstore`)**:
  - Performs `vectorstore.similarity_search_with_relevance_scores(query, k=5)` to find top 5 chunks.
  - Filters out any chunk whose score is below `SIMILARITY_THRESHOLD` (0.2).
  - If nothing passes the threshold, returns `"NO_DOCUMENTS_FOUND"`.
  - Formats passing chunks into a human-readable string displaying `[filename, page X]` and the exact excerpt.
- **Lines 61–65 (`search_documents`)**: LangChain `@tool` decorator exposing vector search to the LLM. It extracts the `vectorstore` directly from `runtime.context`.
- **Lines 68–77 (`web_search_fallback`)**: LangChain `@tool` decorator invoking the Tavily Search API. Wrapped in `try...except` so that web search rate limits or network errors return a helpful message instead of crashing the entire agent.

---

### File 5: `agent/guardrails.py`
Implements two-tier input security: Microsoft Presidio PII anonymization and Gemini safety classification.

```python
5: from presidio_analyzer import AnalyzerEngine
6: from presidio_analyzer.nlp_engine import SpacyNlpEngine
7: from presidio_anonymizer import AnonymizerEngine
8: from pydantic import BaseModel, Field
...
16: PII_ENTITIES = [
17:     "EMAIL_ADDRESS", "PHONE_NUMBER", "IBAN_CODE",
18:     "CREDIT_CARD", "IP_ADDRESS", "CRYPTO",
19: ]
...
26: class SafetyVerdict(BaseModel):
27:     unsafe: bool = Field(description="True for prompt injection or clearly harmful requests")
28:     reason: str
...
33: @cache
34: def _presidio() -> tuple[AnalyzerEngine, AnonymizerEngine]:
...
41: def mask_pii(text: str) -> str:
...
49: async def check_safety(text: str) -> SafetyVerdict:
...
57: async def input_guard(state: AgentState):
...
73: def route_after_input_guard(state: AgentState):
```

#### Detailed Line-by-Line Explanation:
- **Lines 16–23 (`PII_ENTITIES`)**: Specifies exactly which data to mask: emails, phone numbers, IBANs, credit cards, IP addresses, and crypto wallet addresses. Notice names and organizations are **intentionally excluded** because users frequently ask document questions about people or company names (e.g., "Who authored this report?").
- **Lines 26–30 (`SafetyVerdict`)**: A Pydantic schema enforcing structured output from the guard model: a boolean `unsafe` flag and an explanatory `reason`.
- **Lines 33–38 (`_presidio`)**: Uses `@cache` so the spaCy NLP engine (`en_core_web_sm`) and Presidio Analyzer/Anonymizer load once in memory rather than reloading on every message.
- **Lines 41–46 (`mask_pii`)**: Runs Presidio analysis on input text. If sensitive entities are found, replaces them with sanitized tokens (e.g. `<EMAIL_ADDRESS>`).
- **Lines 49–54 (`check_safety`)**: Asks `GUARD_MODEL` (`gemini-3.5-flash-lite`) using `.with_structured_output(SafetyVerdict)` whether the message is a prompt injection or harmful request.
- **Lines 57–70 (`input_guard`)**:
  - Traverses history to mask PII in user messages.
  - Takes the latest user question, sanitizes it, and checks safety.
  - If `verdict.unsafe` is `True`, returns an `AIMessage` with `BLOCKED_MESSAGE`.
  - Otherwise, returns the sanitized messages.
- **Lines 73–75 (`route_after_input_guard`)**: Conditional router. If the last message is already an `AIMessage` (the block message), directs execution straight to `end`. Otherwise, routes to `call_llm`.

---

### File 6: `agent/nodes.py`
Defines the main LLM execution node and loop decision logic.

```python
1: from langchain_litellm import ChatLiteLLM
2: from agent.agent_state import AgentState
3: from agent.prompts import system_prompt
4: from agent.tools import search_documents, web_search_fallback
5: 
6: tools = [search_documents, web_search_fallback]
7: 
8: async def call_llm(state: AgentState):
9:     llm = ChatLiteLLM(
10:         model=state["model"],
11:         streaming=True,
12:         temperature=0.0,
13:         stream_options={"include_usage": True},
14:     )
15:     llm_with_tools = llm.bind_tools(tools)
16:     response = await llm_with_tools.ainvoke([system_prompt()] + state["messages"])
17:     return {"messages": [response]}
18: 
19: def should_continue(state: AgentState):
20:     last = state["messages"][-1]
21:     if hasattr(last, "tool_calls") and last.tool_calls:
22:         return "tools"
23:     return "end"
```

#### Detailed Line-by-Line Explanation:
- **Line 7 (`tools = [...]`)**: Lists the two tools available to the agent: document search and Tavily web search.
- **Lines 10–14 (`ChatLiteLLM`)**: Configures the LLM:
  - `model=state["model"]`: Dynamically uses the model selected by the user.
  - `streaming=True`: Enables token-by-token streaming.
  - `temperature=0.0`: Maximizes deterministic, factual answers.
  - `include_usage=True`: Captures token counts for cost monitoring in Langfuse.
- **Line 17 (`llm_with_tools = llm.bind_tools(tools)`)**: Uses LiteLLM tool-calling to convert tool signatures into function schemas understood by Gemini.
- **Line 18 (`await llm_with_tools.ainvoke(...)`)**: Calls the LLM asynchronously with `system_prompt()` prepended to the conversation messages.
- **Lines 22–26 (`should_continue`)**: Checks the LLM's response. If the LLM returned `tool_calls` (i.e. it decided it needs to search), it routes to `"tools"`. If the LLM generated a final text answer, it routes to `"end"`.

---

### File 7: `agent/graph.py`
Assembles the nodes and edges into a compiled LangGraph state machine.

```python
1: from langgraph.graph import END, START, StateGraph
2: from langgraph.prebuilt import ToolNode
...
9: def build_graph():
10:     graph = StateGraph(AgentState, context_schema=AgentContext)
11: 
12:     graph.add_node("input_guard", input_guard)
13:     graph.add_node("call_llm", call_llm)
14:     graph.add_node("tools", ToolNode(tools))
15: 
16:     graph.add_edge(START, "input_guard")
17:     graph.add_conditional_edges(
18:         "input_guard", route_after_input_guard, {"call_llm": "call_llm", "end": END}
19:     )
20:     graph.add_conditional_edges(
21:         "call_llm", should_continue, {"tools": "tools", "end": END}
22:     )
23:     graph.add_edge("tools", "call_llm")
24: 
25:     return graph.compile()
```

#### Detailed Line-by-Line Explanation:
- **Line 10**: Initializes `StateGraph` using our `AgentState` schema and `AgentContext` runtime context.
- **Lines 12–14**: Adds three execution nodes:
  - `input_guard`: Checks PII and safety.
  - `call_llm`: Generates answers or tool requests.
  - `tools`: Prebuilt `ToolNode` that executes the tool requested by the model.
- **Line 16**: Execution always begins at `START -> input_guard`.
- **Lines 17–19**: After `input_guard`, calls `route_after_input_guard`. If safe, goes to `call_llm`; if unsafe, branches directly to `END`.
- **Lines 20–22**: After `call_llm`, calls `should_continue`. If tool calls are present, goes to `tools`; if final text answer, branches to `END`.
- **Line 23**: After `tools` completes its search, an edge loops back to `call_llm` so the model can inspect the search results and form an answer.
- **Line 25**: Compiles and returns the runnable graph.

---

### File 8: `main.py`
The heart of the application: integrates Chainlit UI, user sessions, streaming, document uploading, automated summarization, and Langfuse observability.

```python
1: from functools import cache
2: from typing import cast
3: import chainlit as cl
...
29: load_dotenv()
...
32: @cache
33: def get_embeddings() -> HuggingFaceEmbeddings:
...
39: def mask_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
...
56: Langfuse(mask_otel_spans=mask_spans)
57: langfuse_config = RunnableConfig(callbacks=[CallbackHandler()])
...
60: @cl.on_chat_start
61: async def on_chat_start():
...
86: @cl.on_settings_update
87: async def on_settings_update(settings):
...
91: @cl.on_message
92: async def on_message(message: cl.Message):
```

#### Detailed Line-by-Line Explanation:
- **Lines 32–36 (`get_embeddings`)**: Cached loader for HuggingFace embeddings. Using `@cache` ensures the model weights are loaded once in RAM.
- **Lines 39–53 (`mask_spans`)**: Langfuse OpenTelemetry hook. Before any telemetry trace is sent over the internet to Langfuse, this iterates over all trace attributes and applies `mask_pii()`. This guarantees user PII never leaves your server even in debug logs.
- **Lines 56–57**: Instantiates `Langfuse` client with trace masking and configures the LangChain `CallbackHandler`.
- **Lines 60–84 (`on_chat_start`)**: Triggers when a user opens the web page:
  - Compiles a fresh `graph` and stores it in `cl.user_session`.
  - Creates a dedicated in-memory `Chroma` vectorstore for this user session (ensuring user privacy between sessions).
  - Initializes chat `history = []`.
  - Sends a UI settings dropdown (`cl.ChatSettings`) letting the user choose their preferred LLM.
- **Lines 86–89 (`on_settings_update`)**: Updates `user_session["model"]` when the user selects a different model.
- **Lines 91–133 (Document Upload Handling in `on_message`)**:
  - Checks if `message.elements` has uploaded files.
  - For each file, calls `process_document()` to chunk and embed into `vectorstore`.
  - Creates a UI spinner (`cl.Step(name="create summary...")`).
  - Calls Gemini with a 3-4 sentence summarization prompt on the document's introduction.
  - Appends an `upload_notice` containing the summary to the session history so the agent knows the document is available.
- **Lines 134–163 (Agent Execution & Streaming in `on_message`)**:
  - Appends the user's question as a `HumanMessage`.
  - Streams the graph execution using `graph.astream_events(..., version="v2")`.
  - Listens for `"on_chat_model_stream"` on the `call_llm` node and immediately streams tokens to the UI with `answer.stream_token(chunk.content)`.
  - If the `input_guard` blocks the message, streams the refusal message.
- **Lines 163–184 (Production Error Handling)**:
  - Gracefully catches `RateLimitError`, `MidStreamFallbackError`, `BadRequestError`, and `ServiceUnavailableError`.
  - Rather than crashing with an unhandled Python traceback, sends clean, user-friendly error banners directly in the chat UI.
- **Lines 186–188**: Commits the final answer to history and updates `cl.user_session`.

---

### File 9: `mcp_server/ingest.py` & `mcp_server/server.py`
Provides Model Context Protocol (MCP) support so external AI assistants (like Claude Code) can search your files.

#### Ingest (`mcp_server/ingest.py`):
```python
18: def load_folder(folder: str) -> list[Document]:
...
29: if __name__ == "__main__":
30:     pages = load_folder(sys.argv[1])
31:     shutil.rmtree(KNOWLEDGE_BASE_DIR, ignore_errors=True)
32:     Chroma.from_documents(
33:         RecursiveCharacterTextSplitter(
34:             chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
35:         ).split_documents(pages),
36:         HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL),
37:         persist_directory=KNOWLEDGE_BASE_DIR,
38:         collection_metadata={"hnsw:space": "cosine"},
39:     )
```
- Scans an entire directory for PDF, TXT, and Markdown files.
- Cleans and rebuilds the persistent Chroma database in `data/chroma`.
- Allows batch offline indexing of corporate documents.

#### Server (`mcp_server/server.py`):
```python
5: from mcp.server.fastmcp import FastMCP
...
10: mcp = FastMCP("knowledge-base", host=MCP_HOST, port=MCP_PORT)
...
24: @mcp.tool()
25: def search_documents(query: str) -> str:
...
30: @mcp.tool()
31: def list_documents() -> list[str]:
...
37: if __name__ == "__main__":
38:     mcp.run(transport="streamable-http")
```
- Uses `FastMCP` to serve tools over standard Streamable HTTP at `http://127.0.0.1:8001/mcp`.
- Exposes two tools:
  - `search_documents(query)`: Reuses the same `search_vectorstore` logic from the main agent.
  - `list_documents()`: Lists all indexed document filenames.
- Requires no external LLM API keys because it only performs embedding search.

---

### File 10: `evals/test_guardrail_eval.py` & `evals/test_rag_eval.py`
Automated evaluation test suites ensuring safety and factual accuracy.

- **`test_guardrail_eval.py`**:
  - Tests 15 prompt injection & jailbreak attacks + 10 benign edge cases (like questions containing words like "override" or "ignore" in normal contexts).
  - Asserts that attack detection rate is $\ge 90\%$ and false positives $\le 1$.
- **`test_rag_eval.py`**:
  - Tests 20 complex questions against a fictional 6-page report (`nordheide_solar_park_report.pdf`).
  - Uses `DeepEval` metrics:
    - **Correctness (GEval)**: Does the answer match the expected ground truth?
    - **Answer Relevancy**: Does the answer directly address the user's prompt?
    - **Faithfulness**: Are all statements supported by retrieved chunks (no hallucination)?
    - **Contextual Precision**: Are the most relevant chunks ranked at the top?
  - Logs all scores into a dedicated Langfuse evaluation environment.

---

### File 11: `Dockerfile`
Optimized Docker container configuration:

```dockerfile
1: FROM python:3.13-slim
2: RUN useradd -m -u 1000 user
3: WORKDIR /home/user/app
4: RUN chown user:user /home/user/app
5: USER user
6: ENV PATH="/home/user/.local/bin:$PATH"
7: RUN pip install --no-cache-dir uv
8: COPY --chown=user pyproject.toml uv.lock ./
9: RUN uv sync --frozen --no-dev
10: # Download embedding model at build time:
11: COPY --chown=user config.py ./
12: RUN uv run --no-dev python -c "from sentence_transformers import SentenceTransformer; from config import EMBEDDING_MODEL; SentenceTransformer(EMBEDDING_MODEL)"
13: COPY --chown=user . .
14: EXPOSE 7860
15: CMD ["uv", "run", "--no-sync", "chainlit", "run", "main.py", "--host", "0.0.0.0", "--port", "7860", "--headless"]
```
- **Security**: Runs as non-root user `user` (UID 1000).
- **Fast Build**: Uses `uv` for reproducible, lightning-fast dependency installation.
- **Build-time Model Caching (Lines 11–12)**: Downloads the HuggingFace embedding model during `docker build`. This prevents the container from re-downloading 100+ MB on every container restart, cutting boot time from minutes to seconds.

---

### File 12: `infra/main.tf` & `infra/github.tf`
Production Infrastructure as Code for AWS ECS Fargate:
- **`aws_budgets_budget`**: Alerts via email if monthly cloud costs exceed $1.00 USD.
- **`aws_ecr_repository`**: Secure private Docker registry.
- **`aws_ssm_parameter`**: Injects API keys (`GEMINI_API_KEY`, `TAVILY_API_KEY`, `LANGFUSE_*`) securely into containers as environment variables without hardcoding.
- **`aws_ecs_cluster` & `aws_ecs_task_definition`**: Runs on AWS Graviton (ARM64) for lower cost and high performance.
- **`aws_lb` & `aws_lb_target_group`**: Application Load Balancer with sticky cookies (`lb_cookie`) and a 300-second idle timeout, essential for keeping Chainlit's WebSocket streaming connections alive.
- **`infra/github.tf`**: Uses AWS OIDC (OpenID Connect) so GitHub Actions can build and deploy without saving permanent AWS Secret Access Keys in GitHub.

---

## 5. Step-by-Step Execution Guide

### 1. Local Setup
```bash
# Clone the repository
git clone https://github.com/Alex-Resch/langgraph-rag-agent.git
cd langgraph-rag-agent

# Install dependencies using uv
uv sync

# Configure your API keys in .env
cp .env.example .env
```

Your `.env` should look like:
```env
GEMINI_API_KEY="your-gemini-key"
TAVILY_API_KEY="your-tavily-key"
LANGFUSE_PUBLIC_KEY="pk-lf-..."
LANGFUSE_SECRET_KEY="sk-lf-..."
LANGFUSE_BASE_URL="https://cloud.langfuse.com"
```

### 2. Run the Web Application
```bash
uv run chainlit run main.py -w
```
Open **`http://localhost:8000`** in your browser. Upload any PDF or text file and start chatting!

### 3. Run Quality & Security Checks
```bash
# Linting & Code formatting
uv run ruff check . && uv run ruff format --check .

# Static type checking
uv run pyright

# Unit tests (54 tests, no external API calls required)
uv run pytest

# Run automated DeepEval quality & guardrail evaluations
uv run pytest evals -s
```

### 4. Run the Standalone MCP Server
```bash
# Ingest local documents into the knowledge base
uv run python -m mcp_server.ingest path/to/your/documents

# Start the FastMCP server
uv run python -m mcp_server.server
```
Add to Claude Code or Cursor:
```bash
claude mcp add --transport http knowledge-base http://127.0.0.1:8001/mcp
```

---

## 6. Summary of Architectural Decisions & Best Practices

1. **Why LangGraph instead of standard chains?**
   Standard RAG chains are rigid and linear. LangGraph allows an agent to make decisions: look up a document, inspect the findings, realize it needs more info, call web search, and loop back before writing a final answer.
2. **Two-Tier Input Guardrail:**
   Rather than relying on one catch-all prompt, Presidio handles deterministic PII masking with NLP patterns, while Gemini 2.5 Flash Lite handles semantic prompt injection detection.
3. **Intentional Absence of Output Guardrails:**
   Because each user has an isolated in-memory vector store, documents cannot leak across sessions. Furthermore, running output guardrails would block real-time token streaming and increase latency.
4. **Secretless Cloud Deployment:**
   By utilizing AWS OIDC in Terraform, GitHub Actions authenticates using short-lived cryptographic tokens instead of long-lived access keys, eliminating credential leak risks.

---
*Created as part of the LangGraph RAG Agent comprehensive technical reference.*
