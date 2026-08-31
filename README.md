# Enterprise AI Research Agent

A submission for the MODUS Enterprise AI Build Challenge — **Assignment 9: Enterprise AI Research Agent**.

## What this application does

Given a research question (e.g. *"What are the main security risks of AI-generated code?"*), the system:

1. **Plans** the question into 4–6 distinct, researchable sub-questions across different dimensions (e.g. security, quality, workforce, technology, cost, adoption) — generated dynamically by the LLM, not hard-coded to any specific topic.
2. **Checks existing knowledge** — before doing any new web research, it semantically searches a persistent vector store (ChromaDB) for relevant findings already collected from *previous* research sessions.
3. **Reuses evidence across sessions** — if sufficient relevant knowledge already exists, matching findings are copied into the current question's evidence set (preserving traceability to their original source) and no new search is performed.
4. **Searches the web** (via Tavily) only when existing knowledge is insufficient, and stores every discovered source with metadata and full content.
5. **Extracts structured findings** from each source using an LLM, with each finding tagged by category and confidence.
6. **Compares evidence** pairwise, classifying relationships as `supports`, `contradicts`, `partial_overlap`, or `unclear`.
7. **Detects contradictions** — a purely deterministic step (no LLM call) that filters the comparison results for genuine conflicts.
8. **Generates a traceable conclusion** per sub-question, synthesized from all its findings and evidence relationships, explicitly acknowledging disagreement when it exists.
9. **Loops** across every sub-question, then finishes.

Every conclusion can be traced back through its findings to the original source — the system does not produce opinions detached from evidence, and it does not silently pick a "winning" side when sources disagree.

A brand-new research question — including a topic completely unrelated to earlier sessions — is processed by exactly this same pipeline, with no code changes and no hard-coded logic tied to any specific topic.

## Architecture

```
USER INTERFACE (Streamlit)
        ↕ HTTP
APPLICATION / API LAYER (FastAPI)
        ↕
AI INTELLIGENCE LAYER (LangGraph orchestration + Groq LLM)
        ↕
DATA & KNOWLEDGE LAYER (SQLite relational store + ChromaDB vector store)
        ↕
EXTERNAL RESEARCH (Tavily web search)
```

### Component breakdown

| Layer | Component | Responsibility |
|---|---|---|
| UI | `frontend/app.py` | Streamlit UI — start research, poll status, browse findings/conclusions/contradictions |
| API | `backend/api/research.py` | FastAPI endpoints — session creation, status, results |
| API | `backend/main.py` | FastAPI app entrypoint |
| Orchestration | `backend/research/graph.py` | LangGraph workflow — all research pipeline nodes and routing |
| Orchestration | `backend/research/runner.py` | Runs the graph as a background task, manages session status |
| AI | `backend/services/ai_service.py` | Application-level AI interface — planning, extraction, comparison, conclusion synthesis |
| AI | `backend/services/groq_service.py` | Groq-specific LLM client — rate limiting, retries, reasoning-effort tuning |
| Search | `backend/services/search_service.py` | `SearchProvider` interface + `TavilySearchProvider` implementation |
| Knowledge | `backend/services/chroma_service.py` | ChromaDB wrapper — embedding, semantic search (cosine similarity) |
| Data | `backend/db/models.py` | SQLAlchemy models — the full relational schema |
| Data | `backend/db/repositories.py` | Data-access functions (CRUD only — no business logic) |
| Data | `backend/db/database.py` | SQLite engine/session setup |

### Why this separation

The AI/services/data/API layers are cleanly separated so that any one of them can be replaced independently:

- **LLM provider**: `AIService` never calls Groq directly — it depends on `GroqLLMService`. Swapping providers means changing one constructor argument, not touching the LangGraph workflow.
- **Search provider**: `SearchProvider` is an abstract interface; `TavilySearchProvider` is one implementation. A different provider (or a local corpus) can be substituted without touching any graph node.
- **Relational database**: the repository layer is the only thing that touches SQLAlchemy models directly. Moving from SQLite to PostgreSQL later requires no changes to the research workflow.

## Database schema

```
research_sessions
  └── research_questions
        ├── findings ──→ sources
        │     └── finding_relationships (supports/contradicts/partial_overlap/unclear)
        └── conclusions
              └── conclusion_findings ──→ findings ──→ sources

pipeline_errors  (non-fatal errors logged per session/node, don't halt the run)
```

This structure **is** the traceability chain: a conclusion links to its findings, each finding links to its source, and finding-to-finding relationships capture agreement/disagreement between pieces of evidence.

## Technology stack

All components are free, open-source, or free-tier — no paid licenses are required to run or evaluate this project.

| Component | Technology | Notes |
|---|---|---|
| Backend framework | FastAPI | Async, background task execution |
| Orchestration | LangGraph | Stateful multi-node workflow with conditional routing |
| LLM | Groq (`openai/gpt-oss-20b`) | Free tier: 30 req/min, 6,000 tokens/min, 200,000 tokens/day |
| Web search | Tavily | Free tier: 1,000 credits/month |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Runs fully locally, no API key |
| Vector store | ChromaDB | Local, persistent, configured for cosine similarity |
| Relational database | SQLite | File-based, zero setup, persists across restarts |
| UI | Streamlit | Thin client — no business logic |
| HTTP client | `requests` | Frontend → backend calls |

### What happens if a free-tier external service becomes unavailable

- **Groq**: `GroqLLMService` is the single point of contact with Groq; `AIService` depends on the abstraction, not the provider. A different LLM provider (or a local model via Ollama) can be substituted by changing the constructor argument, without touching the research workflow. The service already includes exponential-backoff retry handling for rate limits and transient errors.
- **Tavily**: `SearchProvider` is an abstract base class; `TavilySearchProvider` is one implementation. A different search API, or a locally supplied research corpus, can be substituted behind the same interface with no changes to the graph.
- **Preference for local/reproducible components**: SQLite, ChromaDB, and the embedding model all run locally with no external dependency, keeping the "core intelligence" (persistence, retrieval, orchestration) independent of any single paid or rate-limited service.

## Known limitations (honest disclosure)

- **Research quality depends on the availability and quality of web search results.** Sparse or low-quality source material for a given sub-question will produce correspondingly thinner findings and conclusions.
- **LLM-generated findings and conclusions may occasionally require human verification.** Extraction and synthesis are grounded in retrieved source content (the model is explicitly instructed not to invent facts), but LLM output can still occasionally be imprecise.
- **API rate limits can increase research execution time.** Groq's free-tier limits (30 requests/minute, 200,000 tokens/day) can cause individual steps to retry with backoff; the pipeline is designed to continue and log non-fatal errors rather than halt.
- **Semantic knowledge reuse is dimension-filtered and requires sufficient evidence before triggering.** `check_existing_knowledge_node` only considers ChromaDB matches whose stored `dimension` matches the current sub-question's dimension, and only treats coverage as sufficient once at least 3 dimension-matched findings from at least 2 distinct sources are found. Cross-dimension findings (e.g. a `security`-tagged finding for a `quality`-dimension question) are never copied into a question's evidence set.
- **Contradiction detection classifies relationships; it does not resolve them.** The system deliberately does not decide which of two conflicting sources is "correct" — it surfaces the disagreement and lets the user see both sides. This is a design choice, not a limitation of the model.
- **No authentication or multi-tenancy.** Out of scope for this challenge; the architecture (service abstraction, repository layer) is structured so that these could be added later without a redesign.
- **Not yet deployed to a production environment.** Developed and tested locally. For production deployment: containerize with Docker, move to PostgreSQL, add secrets management, and deploy the API/background processing on a cloud platform.

## Setup instructions

### Prerequisites
- Python 3.12+
- A free [Groq API key](https://console.groq.com)
- A free [Tavily API key](https://tavily.com)

### Installation

```bash
git clone https://github.com/prasan107/Enterprise-AI-Research-Agent.git
cd enterprise-research-agent

python -m venv .venv
# Windows:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

### Running the application

You need two terminals, both with the virtual environment activated.

**Terminal 1 — start the backend:**
```bash
python -m uvicorn backend.main:app --reload
```
The API will be available at `http://127.0.0.1:8000`. Confirm it's running by visiting `http://127.0.0.1:8000/health`.

**Terminal 2 — start the UI:**
```bash
streamlit run frontend/app.py
```
This opens the UI in your browser, typically at `http://localhost:8501`.

### Using the application

1. Enter a research question in the text box and click **Start Research**.
2. The page will show live status (`planning` → `researching` → `complete`) and auto-refresh while the pipeline runs.
3. Once complete, browse the **Findings**, **Conclusions**, and **Contradictions** tabs.
4. To revisit a previous session without starting new research (and without consuming any API quota), enter its session ID under **"Or view an existing session by ID"** and click **Load session**.

## Testing approach

This project was built using a strict vertical-slice methodology: every pipeline node was implemented and tested in isolation — with real infrastructure (real SQLite writes, real ChromaDB queries, real Groq/Tavily calls where relevant) — before being wired into the full LangGraph workflow. Isolated test scripts for each stage are in `tests/`.

This approach caught several real bugs before they could compound:
- ChromaDB defaults to L2 (Euclidean) distance, not cosine — the collection had to be explicitly configured with `hnsw:space="cosine"` to match the similarity-threshold logic.
- Tavily's default search response is a short snippet (a few hundred characters); `include_raw_content="markdown"` was required to retrieve full article text for reliable evidence extraction.
- The `openai/gpt-oss-20b` model is a reasoning model that consumes part of its token budget on internal reasoning before writing an answer; without `reasoning_effort="low"` and adequately sized `max_tokens`, it could return empty responses under `finish_reason: "length"`.

## Demo

The application demonstrates the complete research workflow end-to-end:

1. User enters a research question in the Streamlit UI.
2. The FastAPI backend creates a research session and returns immediately (async execution — the UI polls status rather than blocking).
3. The LangGraph workflow generates 4-6 research sub-questions dynamically.
4. For each sub-question, existing knowledge is checked via ChromaDB (dimension-filtered semantic search).
5. New web research via Tavily is performed only when existing coverage is insufficient.
6. Findings are extracted from source content and stored with full source traceability.
7. Evidence relationships (supports/contradicts/partial_overlap/unclear) are computed pairwise and persisted.
8. Contradictions are deterministically filtered from those relationships (no additional LLM call).
9. A conclusion is generated per sub-question, explicitly acknowledging disagreement when contradictions exist.
10. The Streamlit UI displays findings, conclusions, and contradictions, grouped by dimension.

**Example completed session** (session used for demo recording — no new API quota consumed):
Question: *"What are the main security risks of AI-generated code?"*
- 4 dimensions researched: Security, Quality, Workforce, Technology
- 20 findings extracted across 4 dimensions
- 3 contradictions detected (all within the Quality dimension — conflicting evidence on whether AI-generated code improves or degrades code quality)
- 4 traceable conclusions generated, each explicitly noting agreement or disagreement in the underlying evidence

## AI-assisted development disclosure

This project was built with the assistance of Claude (Anthropic) for architecture design, code generation, and debugging throughout the 2-day build. Every major component, design decision, and trade-off described in this README and demonstrated in the live walkthrough was reviewed and understood by the developer, consistent with the challenge's guidance that AI coding assistants may be used provided the candidate can explain what they submit.

## Project structure

```
enterprise-research-agent/
├── backend/
│   ├── main.py                    # FastAPI entrypoint
│   ├── api/
│   │   └── research.py            # HTTP endpoints
│   ├── db/
│   │   ├── database.py            # SQLite engine/session
│   │   ├── models.py              # SQLAlchemy models
│   │   └── repositories.py        # Data-access functions
│   ├── services/
│   │   ├── ai_service.py          # AIService (provider-independent interface)
│   │   ├── groq_service.py        # GroqLLMService
│   │   ├── search_service.py      # SearchProvider / TavilySearchProvider
│   │   └── chroma_service.py      # ChromaService (vector store)
│   └── research/
│       ├── graph.py                # LangGraph nodes, routing, state
│       └── runner.py               # Background execution + status management
├── frontend/
│   └── app.py                      # Streamlit UI
├── tests/                          # Isolated node tests + full pipeline test
├── data/                           # SQLite DB + ChromaDB persistent storage (gitignored)
├── requirements.txt
├── .env.example
└── README.md
