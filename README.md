# Enterprise AI Research Agent

[![Python CI](https://github.com/prasan107/Enterprise-AI-Research-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/prasan107/Enterprise-AI-Research-Agent/actions/workflows/ci.yml)

An AI-powered enterprise research system built for the **MODUS Enterprise AI Build Challenge — Assignment 9**.

The application accepts a research question, breaks it into focused sub-questions, searches for relevant information, checks previously collected knowledge, compares evidence across sources, detects contradictions, and generates traceable conclusions.

The system also supports interruptible research execution, allowing users to cancel active research sessions while preserving findings already collected.

The goal is to make multi-dimensional research more systematic, reusable, transparent, and reliable.

## What the Application Does

Given a research question such as:

*"What are the major applications of retrieval-augmented generation (RAG) in enterprise knowledge management?"*

The system performs the following workflow:

1. **Research Planning** – Breaks the main question into 4–6 distinct, researchable sub-questions across relevant dimensions.
2. **Knowledge Reuse** – Checks the existing knowledge base for relevant findings before initiating another web search.
3. **Source Discovery** – Uses Tavily to search for additional information when existing knowledge is insufficient.
4. **Source Collection** – Collects and stores relevant source content.
5. **Finding Extraction** – Uses an LLM to extract structured findings from available source content.
6. **Finding Comparison** – Compares findings pairwise to identify supporting evidence, contradictions, and partial overlaps.
7. **Contradiction Detection** – Identifies stored contradiction relationships through deterministic filtering.
8. **Conclusion Generation** – Produces conclusions supported by collected findings and their sources.
9. **Knowledge Persistence** – Stores research sessions, findings, relationships, and conclusions for later retrieval and reuse.
10. **Research Cancellation** – Supports cancellation of active research sessions, including cancellation-aware workflow execution and preservation of already collected findings.

## Architecture

The application uses a modular architecture with a Streamlit frontend, FastAPI backend, LangGraph workflow, external AI and search services, and persistent storage.

```mermaid
flowchart TD
    UI[Streamlit Frontend] -->|HTTP| API[FastAPI Backend]
    API -->|Background Task| G[LangGraph Workflow]

    UI -->|Cancel Request| API
    API --> CM[Cancellation Manager]
    CM -->|Cancellation Event| G

    G --> P[Plan Research]
    P --> K[Check Existing Knowledge]

    K <--> C[(ChromaDB Vector Store)]

    K -->|Sufficient knowledge| R[Reuse Existing Findings]
    K -->|Insufficient knowledge| T[Tavily Web Search]

    T --> S[Collect Sources]
    S --> E[Extract Findings]
    E --> STORE[Store Findings]

    R --> COMP[Compare Findings]
    STORE --> COMP

    COMP --> D[Detect Contradictions]
    D --> CON[Generate Traceable Conclusions]

    G <--> DB[(SQLite Database)]
    CON --> DB

    API -->|Retrieve Results and Status| UI
```

### Architecture Components

| Component | Responsibility |
|---|---|
| Streamlit | User interface for submitting research questions and viewing results |
| FastAPI | Backend API and background research execution |
| LangGraph | Coordinates the multi-stage research workflow |
| Groq | Provides LLM inference |
| Tavily | Discovers relevant web sources |
| ChromaDB | Stores and retrieves semantically similar findings |
| Sentence Transformers | Generates text embeddings |
| SQLite | Persists sessions, questions, findings, relationships, and conclusions |
| Cancellation Manager | Coordinates cancellation requests across active research sessions |

### Knowledge Reuse

The system checks the existing ChromaDB knowledge base before performing additional web research.

- When relevant existing knowledge is sufficient, the workflow can reuse stored findings.
- When existing knowledge is insufficient, the workflow searches for additional sources.
- Newly extracted findings are stored for potential reuse in future research sessions.

This reduces unnecessary repeated searches and helps the application build a reusable research knowledge base.

## Frontend

The current frontend is implemented using **Streamlit** in `frontend/app.py`.

It provides a functional interface for interacting with the research workflow:

- Submit a research question.
- Start a new research session.
- Poll the backend for workflow progress.
- Load an existing research session using its session ID.
- Cancel an active research session.
- View cancellation progress and session status.
- View extracted findings.
- View generated conclusions.
- Review detected contradictions.

Research results are organized into separate **Findings**, **Conclusions**, and **Contradictions** tabs, with information grouped by research dimension.

The Cancel Research functionality allows users to interrupt active research. Findings already persisted before cancellation remain available when the session is loaded again.

The current frontend is a functional research interface rather than a fully customized production-style dashboard. Visual improvements remain a separate enhancement.

## API Endpoints

The FastAPI backend exposes the following research and health-check endpoints.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Check backend health |
| `POST` | `/research` | Create a research session and initiate the background workflow |
| `GET` | `/research` | Retrieve research sessions |
| `GET` | `/research/{session_id}` | Retrieve a research session and its status |
| `POST` | `/research/{session_id}/cancel` | Request cancellation of an active research session |
| `GET` | `/research/{session_id}/findings` | Retrieve extracted findings |
| `GET` | `/research/{session_id}/conclusions` | Retrieve generated conclusions |
| `GET` | `/research/{session_id}/contradictions` | Retrieve detected contradictions |

For implementation details, see `backend/api/research.py`.

## Research Cancellation

The application implements end-to-end cancellation across the API, research runner, LangGraph workflow, AI service layer, and frontend.

### Cancellation Flow

1. The user requests cancellation through the frontend.
2. The frontend sends a cancellation request to the FastAPI endpoint.
3. The backend updates the session status to `cancelling`.
4. The Cancellation Manager signals the active research execution using a thread-safe cancellation event.
5. LangGraph nodes check the cancellation event at appropriate execution boundaries.
6. Cancellation-aware AI requests, rate-limiter waits, and retry delays can be interrupted.
7. The research runner finalizes the session with the `cancelled` status.

### Cancellation Features

- Thread-safe cancellation management for active research sessions.
- Cancellation-aware LangGraph node execution.
- Cancellation checks around external AI and search operations.
- Interruptible rate-limiter waits and retry delays.
- Safe handling of cancellation and completion status transitions.
- Preservation of findings already stored before cancellation.
- Frontend status handling for `cancelling` and `cancelled`.
- Handling of cancellation requests when a session is already terminal or no longer has an active execution.

Cancellation is cooperative: an external operation already in progress may need to return before execution can stop. The workflow checks cancellation at defined boundaries rather than forcibly terminating an external API request.

## Database Design

The application uses SQLite for structured persistence and ChromaDB for semantic retrieval.

The SQLAlchemy data model includes:

| Model | Purpose |
|---|---|
| `ResearchSession` | Stores individual research sessions |
| `ResearchQuestion` | Stores generated sub-questions and their research dimensions |
| `Source` | Stores reusable collected sources and their content |
| `Finding` | Stores extracted claims linked to questions and sources |
| `FindingRelationship` | Stores comparisons between findings, including contradictions |
| `Conclusion` | Stores synthesized conclusions for research questions |
| `ConclusionFinding` | Links conclusions to their supporting findings |
| `PipelineError` | Records non-fatal errors encountered during research execution |

ChromaDB complements the relational database by enabling semantic retrieval of previously collected findings.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.12 |
| Frontend | Streamlit |
| Backend | FastAPI, Uvicorn |
| Workflow Orchestration | LangGraph |
| LLM Inference | Groq |
| Web Search | Tavily |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Relational Database | SQLite, SQLAlchemy |
| Testing | Pytest |
| Containerization | Docker, Docker Compose |
| CI | GitHub Actions |

## Engineering Upgrades

- **Automated testing:** 105 tests passing across application components, API behavior, workflow execution, cancellation, and persistence.
- **End-to-end cancellation:** Implemented cancellation support across the API, LangGraph workflow, AI service layer, rate limiter, and frontend.
- **Persistent container storage:** Docker Compose uses the named `research_agent_data` volume to preserve application data.
- **Continuous integration:** GitHub Actions runs the test suite on pushes and pull requests targeting `main`.
- **Container health checks:** The backend exposes a health endpoint, and the frontend waits for the backend health check before starting.
- **Separated services:** FastAPI and Streamlit run as independent Docker Compose services.
- **Cancellation testing:** Added dedicated tests for cancellation management, graph execution, runner behavior, Groq integration, and rate-limiter interruption.

## Engineering Issues Identified and Resolved

During development and verification, several implementation issues were identified and addressed.

### 1. Vector Similarity Configuration

ChromaDB's default distance configuration did not match the intended cosine-similarity retrieval behavior.

**Resolution:** Explicitly configured the collection to use cosine similarity with `hnsw:space="cosine"`.

### 2. Search Content Extraction

The default Tavily search response did not always provide sufficient page content for detailed finding extraction.

**Resolution:** Configured the search integration to request available raw page content in Markdown format using `include_raw_content="markdown"`.

### 3. LLM Token Usage

The reasoning behavior of `openai/gpt-oss-20b` required attention to token allocation during generation.

**Resolution:** Adjusted reasoning effort and token configuration to support the application's structured research and extraction steps.

### 4. Workflow and Persistence Reliability

The research workflow needed to preserve session data and support reuse across application restarts.

**Resolution:** Used SQLite and ChromaDB persistence with a named Docker Compose volume, and verified that stored data remained available after restarting the containers.

### 5. Research Cancellation and Execution Reliability

The application initially needed a reliable way to stop active research execution without losing findings that had already been collected.

**Resolution:** Implemented a shared cancellation manager, cancellation-aware graph execution, interruptible AI service and rate-limiter waits, safe session status transitions, and frontend cancellation controls.

### 6. Automated Test Isolation

Some comparison tests initialized the actual AI service because they mocked the original service import path rather than the import used by the research graph.

**Resolution:** Corrected the mock targets to patch `backend.research.graph.AIService`, allowing the tests to run independently of a real Groq API key.

## Known Limitations

- Research quality depends on the quality and availability of external sources.
- LLM-generated findings and conclusions require human review.
- Semantic similarity does not guarantee factual equivalence between findings.
- Web search and LLM inference depend on external API availability and usage limits.
- Cancellation is cooperative and cannot guarantee immediate termination of an already-running external request.
- The frontend currently provides functional research controls and result tabs rather than a fully customized dashboard.
- The application has been tested locally using Docker Compose but has not been deployed to a production cloud environment.

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Docker Desktop with Docker Compose support (for containerized execution)
- Groq API key
- Tavily API key

### 1. Clone the Repository

```bash
git clone https://github.com/prasan107/Enterprise-AI-Research-Agent.git

cd Enterprise-AI-Research-Agent
```

### 2. Configure Environment Variables

Create a `.env` file in the project root.

Use `.env.example` as the template:

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

Replace the placeholder values with your API credentials.

Do not commit your `.env` file or expose API keys publicly.

## Running Locally

### Backend

Create and activate a virtual environment:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the backend dependencies:

```powershell
pip install -r requirements.txt
```

Start the FastAPI backend:

```powershell
uvicorn backend.main:app --reload --port 8000
```

Backend:

`http://localhost:8000`

Health check:

`http://localhost:8000/health`

### Frontend

Open another terminal from the project root.

Activate the virtual environment and install the frontend dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r frontend/requirements.txt
```

The frontend reads the backend address from the `API_BASE_URL` environment variable. Its default local address is `http://127.0.0.1:8000`.

To configure it explicitly in PowerShell:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
```

Start Streamlit:

```powershell
cd frontend
streamlit run app.py
```

Frontend:

`http://localhost:8501`

Ensure the FastAPI backend is already running before using the frontend.

## Running with Docker Compose

Docker Compose runs the backend and frontend as separate services.

### 1. Configure Environment Variables

Create the `.env` file using the instructions above.

### 2. Build and Start the Services

From the project root:

```bash
docker compose up --build -d
```

### 3. Access the Application

| Service | URL |
|---|---|
| Streamlit Frontend | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| Backend Health | http://localhost:8000/health |

Inside Docker Compose, the frontend communicates with the backend using the service address `http://api:8000`.

### 4. Check Container Status

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f
```

### 5. Stop the Application

```bash
docker compose down
```

**Persistence note:** The Compose configuration uses a named Docker volume called `research_agent_data` mounted at `/app/data`. It preserves the SQLite database and ChromaDB data across container restarts and ordinary container removal.

Running the following command removes the named volume and its stored data:

```bash
docker compose down -v
```

Use it only when you intentionally want to remove persisted application data.

## Usage

1. Open the Streamlit frontend.
2. Enter a research question.
3. Start a new research session.
4. Allow the workflow to plan sub-questions and collect relevant evidence.
5. Monitor the session as the backend processes the research.
6. Cancel the research if necessary using the Cancel Research control.
7. Review findings organized by research dimension.
8. Examine comparisons and detected contradictions.
9. Review the generated conclusions and their supporting evidence.
10. Revisit an existing session using its session ID.

## Testing and Verification

The project includes automated tests using Pytest.

Run the test suite:

```bash
python -m pytest -q
```

**Latest verified local test result:**

```text
105 passed, 3 warnings
```

The warnings are deprecation-related and did not cause test failures.

### GitHub Actions

The repository includes a GitHub Actions workflow at:

`.github/workflows/ci.yml`

The workflow:

1. Checks out the repository.
2. Sets up Python 3.12.
3. Installs CPU-only PyTorch.
4. Installs project and development dependencies.
5. Executes the Pytest suite.

CI runs on pushes and pull requests targeting the `main` branch.

**Latest verified GitHub Actions result:** Successful for commit `63ac067` (`Fix AI service mocking in comparison tests`).

### Docker Verification

The following were verified during local testing:

- Backend container starts and reports a healthy status.
- Frontend container starts successfully.
- Frontend-to-backend connectivity works.
- Backend health endpoint responds successfully.
- SQLite data persists after container restart.
- ChromaDB data persists after container restart, with 103 stored findings observed during verification.
- Research cancellation was tested, and previously stored findings remained available after cancellation.

These results describe local testing, not a production cloud deployment.

## Example Completed Session

An example completed research session examined:

**"What are the major applications of retrieval-augmented generation (RAG) in enterprise knowledge management?"**

The observed session produced:

| Result | Output |
|---|---:|
| Research dimensions | 4 |
| Extracted findings | 20 |
| Contradictions detected | 3 |
| Generated conclusions | 4 |

The research dimensions included:

- Security
- Quality
- Workforce
- Technology

The session demonstrated the research workflow, from question decomposition and evidence collection to finding comparison, contradiction detection, and traceable conclusion generation.

*These figures describe an example completed research session, not a guaranteed result for every query.*

## AI-Assisted Development

AI tools, including Claude by Anthropic, were used as development assistants during implementation and documentation. The project was developed through iterative implementation, integration, debugging, and testing.

## Project Structure

```text
Enterprise-AI-Research-Agent/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── backend/
│   ├── api/
│   │   └── research.py
│   ├── db/
│   │   ├── models.py
│   │   ├── database.py
│   │   └── repositories.py
│   ├── research/
│   │   ├── cancellation.py
│   │   ├── graph.py
│   │   ├── runner.py
│   │   └── ...
│   ├── services/
│   │   ├── ai_service.py
│   │   ├── groq_service.py
│   │   ├── rate_limiter.py
│   │   └── ...
│   └── main.py
│
├── frontend/
│   ├── app.py
│   ├── Dockerfile
│   └── requirements.txt
│
├── tests/
│
├── data/
│
├── .env.example
├── .gitignore
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── requirements-dev.txt
├── requirements-docker.txt
└── README.md
```

## Future Improvements

- Enhance the Streamlit interface with a more structured, responsive research dashboard.
- Improve research progress visibility and session navigation.
- Add richer visual representations of finding relationships and contradictions.
- Improve observability and error reporting.
- Evaluate deployment options for a production cloud environment.

---

**Repository:** [Enterprise AI Research Agent](https://github.com/prasan107/Enterprise-AI-Research-Agent)

**Developer:** [Prasannaraj S.](https://github.com/prasan107)