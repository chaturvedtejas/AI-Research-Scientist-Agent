# ResearchMind AI — Autonomous Research Scientist: Technical Architecture Document

**Version:** 1.0  
**Target Environment:** Windows 11 (WSL2 + Docker), AMD Ryzen 7, NVIDIA GTX 1650 (4 GB VRAM), 16 GB+ System RAM  
**Architecture Style:** Modular Monolith + Sandboxed Experiment Runner + Stateful Directed Graph (LangGraph)

---

## 1. Project Overview

**ResearchMind AI** is a stateful, evidence-grounded autonomous research assistant designed to execute a disciplined, verifiable subset of the machine learning research lifecycle. Given a natural-language research question (e.g., *"Can lightweight feature selection or class-weighted regularization improve tabular fraud detection under severe class imbalance without increasing inference latency?"*), the system plans a literature investigation, retrieves and parses open-access academic papers, extracts structured methodologies and equations, compares findings across papers to surface evidence-backed research gaps, designs and executes a bounded, reproducible ML experiment against a baseline, and compiles an audit-ready research report with strict citation traceability.

Unlike open-ended "autonomous agent" demos that hallucinate citations or run arbitrary LLM-generated code directly on the user's machine, ResearchMind AI is engineered around three core invariants:
1. **Source Grounding:** Every literature claim must map to a persisted paper ID, source URL, and extracted text chunk.
2. **Safe Reproducible Experimentation:** Experiments execute inside an isolated, resource-capped Docker sandbox using parameterized, schema-validated experiment templates (MVP) rather than unrestricted `exec()` on the host OS.
3. **Hardware Pragmatism:** Heavy reasoning is offloaded to the **Google Gemini API** (cloud), while lightweight embeddings (`384`-dim) and tabular/small-tensor baselines run cleanly on a **Ryzen 7 CPU** and **4 GB GTX 1650 GPU**.

---

## 2. Problem Statement

Junior ML engineers, researchers, and students face three recurring bottlenecks when exploring a new research topic:
1. **Literature Fragmentation & Comprehension Overhead:** Relevant papers are scattered across arXiv, Semantic Scholar, OpenAlex, and Crossref. Reading dense PDFs, decoding mathematical notation, and tracking baselines, datasets, and limitations across 10+ papers manually takes days.
2. **Disconnected Ideation & Validation:** Identifying genuine gaps (e.g., untested datasets, missing ablation baselines, high compute assumptions) and translating them into a clean, reproducible baseline-vs-proposed experiment requires disciplined engineering and tracking.
3. **Unreliable LLM Research Tools:** Generic LLM chat tools frequently fabricate paper titles, authors, DOIs, and benchmark numbers, blur the boundary between published results and simulated guesses, and cannot safely execute real experiments with tracked seeds and metrics.

ResearchMind AI solves this by combining **structured academic API retrieval**, **FAISS vector grounding**, **LangGraph bounded orchestration**, **deterministic SQLite provenance**, and **isolated PyTorch/scikit-learn execution**.

---

## 3. Project Goals and Non-Goals

### 3.1 Project Goals
- **End-to-End Traceable Workflow:** Automate literature search, paper ingestion, structured extraction, comparative analysis, gap detection, experiment design/execution, evaluation, and report synthesis.
- **Zero-Hallucination Citation Policy:** Reject or flag any claim that lacks a verified `paper_id` and supporting excerpt from the local database.
- **Strict Separation of Evidence:** Explicitly separate *Published Literature Results* from *Locally Executed Experimental Results* in both the database and final report.
- **Reproducible Micro-Experiments:** Record dataset provenance, model architecture, hyperparameters, random seed, hardware runtime, baseline metrics, and proposed method metrics. Report null or negative results honestly.
- **Single-Developer Feasibility:** Run comfortably on a Windows Ryzen 7 + GTX 1650 (4 GB VRAM) laptop with free/low-cost API tiers and SQLite zero-config storage.

### 3.2 Non-Goals (Explicit Exclusions)
- **Not a Foundation Model Trainer:** Will NOT train large language models, vision transformers from scratch, or multi-GPU workloads exceeding 4 GB VRAM.
- **Not an Unrestricted Code Interpreter:** Will NOT execute arbitrary, unreviewed LLM-written Python scripts directly on the host Windows filesystem.
- **Not a Universal Academic Paywall Bypass:** Will NOT scrape paywalled publishers (IEEE, Springer, Elsevier) when open-access PDFs are unavailable; falls back gracefully to verified abstracts/metadata.
- **Not a Replacement for Peer Review:** Outputs are structured research prototypes and evidence syntheses, not publication-ready guarantees of novelty.

---

## 4. System Architecture

ResearchMind AI uses a **four-layer modular architecture** designed to run locally via Docker Compose (or native Python + Node during early MVP development):

1. **Presentation Layer (React + TypeScript):**
   - Research query submission console, real-time stage progress tracker (via Server-Sent Events), interactive paper library & comparison matrix, experiment metric dashboard, and Markdown/PDF-exportable report viewer with inline clickable citations.
2. **API & Orchestration Layer (FastAPI + LangGraph):**
   - FastAPI handles REST endpoints, background job scheduling, input validation, and SSE streaming.
   - LangGraph manages the deterministic state machine (`ResearchState`) across the 8 LLM/logic agents and 1 deterministic execution module, enforcing bounded retries, cycle caps, and state checkpointing.
3. **Knowledge & Persistence Layer (SQLite + FAISS + Local File Store):**
   - **SQLite** stores projects, runs, papers, extracted structured fields, claims, experiment configs, metrics, and final reports.
   - **FAISS** stores dense embeddings of chunked paper sections (`abstract`, `methodology`, `results`, `limitations`) using a local Hugging Face embedding model (`BAAI/bge-small-en-v1.5`).
   - **Local Artifact Store (`/data/`)** caches downloaded open-access PDFs, parsed JSON sections, and experiment logs/plots.
4. **Isolated Experiment Execution Layer (Docker Sandbox + PyTorch / scikit-learn):**
   - Runs as a separate, network-disabled container (or restricted subprocess in early local dev) with strict CPU/RAM/VRAM/timeout limits. Executes validated experiment specifications on small benchmark datasets (scikit-learn built-ins, OpenML small tabular datasets, or small Hugging Face datasets) and outputs structured `metrics.json`.

### Design Principle: Avoiding Unnecessary Agents
To maximize reliability and minimize token latency:
- **Deterministic tasks are NOT agents:** PDF downloading, PyMuPDF text parsing, chunking, FAISS indexing, and metric execution are deterministic Python services/modules.
- **Bounded Graph Nodes:** Each of the 9 requested components has a single, crisp responsibility with typed Pydantic input/output schemas. Where a stage fails (e.g., PDF unavailable), deterministic fallback logic handles degradation without spawning meta-supervisor agents.

---

## 5. Mermaid Architecture Diagram

```mermaid
flowchart TB
    subgraph Client["Presentation Layer (React + TypeScript)"]
        UI[Research Console & Report Viewer]
        SSE[SSE Live Progress Stream]
    end

    subgraph Backend["API & Orchestration Layer (FastAPI + LangGraph)"]
        API[FastAPI REST & SSE Server]
        LG[LangGraph State Machine]

        subgraph Agents["Research Workflow Nodes (8 Agents + 1 Execution Module)"]
            A1[1. Research Planner Agent]
            A2[2. Paper Search Agent]
            A3[3. Paper Extraction Agent]
            A4[4. Research Analysis Agent]
            A5[5. Research Gap Analysis Agent]
            A6[6. Experiment Design Agent]
            M7[7. Experiment Execution Module]
            A8[8. Evaluation Agent]
            A9[9. Report Generation Agent]
        end
    end

    subgraph External["External APIs & Academic Sources"]
        GEM[Google Gemini API - AI Studio]
        ARX[arXiv API]
        S2[Semantic Scholar API]
        OAX[OpenAlex API]
        CRF[Crossref API]
    end

    subgraph Storage["Knowledge & Persistence Layer"]
        SQL[(SQLite / PostgreSQL)]
        FAISS[(FAISS Vector Index)]
        HF[HuggingFace Local Embeddings\nbge-small-en-v1.5]
        FS[/Local PDF & Artifact Store/]
    end

    subgraph Sandbox["Controlled Experiment Environment"]
        DOC[Isolated Docker Container\nNo Network / CPU & VRAM Capped]
        ML[PyTorch + scikit-learn Runner]
        DOC --> ML
    end

    UI <-->|HTTP / JSON| API
    SSE <---|Server-Sent Events| API
    API --> LG
    LG --> A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> M7 --> A8 --> A9

    A1 & A3 & A4 & A5 & A6 & A8 & A9 <-->|Structured JSON Calls| GEM
    A2 -->|Priority Search| ARX & S2 & OAX & CRF
    A3 -->|Chunk & Embed| HF --> FAISS
    A3 -->|Store PDFs| FS
    LG <-->|Read / Write State & Provenance| SQL
    A4 & A5 & A9 <-->|Hybrid Retrieval| FAISS
    M7 -->|Submit Validated Config| DOC
    DOC -->|Return metrics.json & logs| M7
```

---

## 6. Agent Responsibilities

> **Architectural Rule:** Every agent receives a slice of `ResearchState`, communicates with Gemini using strict **JSON Schema / Pydantic Structured Outputs** (except deterministic tools/modules), and writes typed updates back to `ResearchState` and SQLite.

| # | Component | Type | Inputs Received | Processing & Logic | Outputs Produced | Failure Handling |
|---|---|---|---|---|---|---|
| **1** | **Research Planner Agent** | LLM Agent (Gemini) | `research_question`, `constraints` (max papers, compute budget) | Decomposes the question into 3–5 focused sub-questions, generates boolean/keyword search queries, defines inclusion criteria (years, domain), and sets target ML task type (classification, regression, NLP, etc.). | `ResearchPlan`: `sub_questions[]`, `search_queries[]`, `task_type`, `target_metrics[]` | Falls back to 2 simplified keyword queries from the raw question if JSON parsing fails (max 2 retries). |
| **2** | **Paper Search Agent** | Tool-Backed Agent | `search_queries[]`, `max_papers` (default: 10–15) | Queries OpenAlex/Semantic Scholar/arXiv in priority order, deduplicates by DOI/arXiv ID/normalized title, ranks by citation velocity + keyword relevance, and selects top $K$ papers with open-access priority. | `CandidatePaper[]`: `paper_id`, `title`, `authors`, `year`, `venue`, `doi`, `arxiv_id`, `pdf_url`, `source_api`, `abstract` | Exponential backoff on 429 rate limits; skips failing provider and continues with remaining providers. |
| **3** | **Paper Extraction Agent** | Pipeline + LLM Agent | `CandidatePaper[]` | **Deterministic step:** Downloads PDF (if OA available), extracts text & equations via PyMuPDF, chunks by section, embeds into FAISS. **LLM step:** Extracts structured fields per paper from full text or abstract fallback. | `ExtractedPaper[]`: `methodology`, `equations_explained[]`, `datasets[]`, `published_results[]`, `limitations[]`, `references[]`, `extraction_source` (`full_pdf` \| `abstract_only`) | If PDF download/parse fails, sets `extraction_source="abstract_only"` and extracts conservatively without guessing missing sections. |
| **4** | **Research Analysis Agent** | LLM Agent (Gemini) + RAG | `ExtractedPaper[]`, `FAISS` retriever, `sub_questions[]` | Performs cross-paper synthesis: builds a comparative matrix (datasets, model families, baselines, metrics, compute cost), explains key mathematical equations in plain intuition + symbolic steps, and flags unsupported or ambiguous claims. | `AnalysisSynthesis`: `comparison_matrix[]`, `equation_breakdowns[]`, `consensus_findings[]`, `unsupported_claims[]` | Verifies every cited `paper_id` exists in SQLite; strips or flags any claim missing a valid `paper_id` + chunk ID. |
| **5** | **Research Gap Analysis Agent** | LLM Agent (Gemini) + RAG | `AnalysisSynthesis`, `ExtractedPaper[]` | Clusters recurring `limitations[]` across papers, identifies under-tested datasets/regimes (e.g., class imbalance, small-data regime, latency constraints), and proposes 2–3 testable hypotheses bounded to local compute. | `GapReport`: `identified_gaps[]` (each linked to `supporting_paper_ids[]`), `proposed_directions[]`, `selected_hypothesis` | If fewer than 2 gaps have $\ge 2$ supporting papers, marks gaps as `preliminary_single_source` rather than inflating confidence. |
| **6** | **Experiment Design Agent** | LLM Agent (Gemini) | `selected_hypothesis`, `hardware_profile` (4 GB VRAM, CPU), `allowed_templates[]` | Selects a pre-approved experiment template (`tabular_classification`, `tabular_regression`, `lightweight_text_cls`, `small_cnn`), picks a small verifiable dataset, defines 1 baseline model + 1 proposed variant, hyperparameters, seed, and evaluation metrics. | `ExperimentSpec` (strict Pydantic schema): `template_id`, `dataset_spec`, `baseline_config`, `proposed_config`, `metrics[]`, `seed`, `timeout_sec` | Rejects specs exceeding VRAM/dataset size caps (e.g., $>50\text{MB}$ or $>100\text{k}$ rows in MVP) and prompts re-selection (max 2 retries). |
| **7** | **Experiment Execution Module** | **Deterministic Service** (No LLM) | `ExperimentSpec` | Translates `ExperimentSpec` into a parameterized run inside the isolated Docker sandbox (no arbitrary code execution). Loads dataset, trains baseline and proposed models with fixed `seed`, captures wall-clock time, peak memory, and metrics. | `ExperimentResult`: `status`, `dataset_source`, `baseline_metrics`, `proposed_metrics`, `execution_time_sec`, `seed`, `artifact_paths[]` | Enforces hard timeout (e.g., 180s). On CUDA OOM, automatically falls back to CPU or reduces batch size once; records `failed` state cleanly without crashing pipeline. |
| **8** | **Evaluation Agent** | Deterministic Math + LLM Agent | `ExperimentResult`, `ExperimentSpec`, `GapReport` | **Deterministic step:** Computes exact deltas ($\Delta = \text{proposed} - \text{baseline}$), relative % change, and paired/CV variance checks. **LLM step:** Interprets whether the hypothesis was supported, inconclusive, or refuted. **Hard Rule:** Cannot claim improvement if $\Delta \le 0$ or within noise threshold. | `EvaluationReport`: `hypothesis_verdict` (`supported` \| `refuted` \| `inconclusive`), `metric_deltas`, `statistical_notes`, `threats_to_validity[]` | Deterministic guard overrides LLM text if the LLM attempts to describe a negative/zero delta as an improvement. |
| **9** | **Report Generation Agent** | LLM Agent (Gemini) + Citation Validator | All persisted SQLite artifacts (`ResearchPlan`, `ExtractedPaper[]`, `AnalysisSynthesis`, `GapReport`, `ExperimentResult`, `EvaluationReport`) | Synthesizes a structured Markdown academic-style report with numbered inline citations `[P1]`, explicit separation between *Section 4: Literature Findings* and *Section 6: Experimental Results*, equation explanations, limitations, and full bibliography with URLs/DOIs. | `FinalReport`: `markdown_content`, `bibliography[]`, `citation_audit_passed` (`bool`), `flagged_claims[]` | Runs a post-generation **Regex & DB Citation Auditor**: any `[Px]` not in SQLite or missing URL triggers automatic correction/flagging before saving. |

---

## 7. Agent Communication Workflow

Agents do **not** pass unstructured chat messages to one another. They communicate exclusively through a shared, strongly typed **LangGraph `ResearchState` (`TypedDict`)** backed by SQLite checkpointing (`langgraph-checkpoint-sqlite`).

### 7.1 Shared State Schema (Simplified)

```python
class ResearchState(TypedDict):
    run_id: str
    research_question: str
    status: Literal["running", "completed", "failed", "partial_completed"]
    current_stage: str
    retry_counts: dict[str, int]          # e.g., {"search": 0, "extract": 1, "experiment": 0}
    max_retries_per_stage: int            # Default: 2
    plan: Optional[ResearchPlan]
    paper_ids: list[str]                  # References to SQLite `papers` table
    extracted_count: int
    analysis_id: Optional[str]
    gap_report_id: Optional[str]
    experiment_spec: Optional[ExperimentSpec]
    experiment_result: Optional[ExperimentResult]
    evaluation_report: Optional[EvaluationReport]
    report_id: Optional[str]
    errors: list[dict]
```

### 7.2 Control Flow & Bounded Loop Rules
- **Recursion Limit:** LangGraph `recursion_limit` is hard-capped at `25` steps per run.
- **Conditional Edges:**
  1. **Search -> Check Paper Count:** If `len(paper_ids) < 3` and `retry_counts["search"] < 2`, broaden query via Planner once; otherwise proceed with available papers (or terminate cleanly with `insufficient_literature` error if `0` papers found).
  2. **Extraction -> Check Valid Papers:** Requires at least 2 extracted papers (`full_pdf` or `abstract_only`) to continue to Analysis.
  3. **Experiment Design -> Schema Validator:** Deterministic Pydantic check validates dataset whitelist, model family, and VRAM/row limits before invoking the Execution Module. If invalid and `retry_counts["design"] < 2`, loops back to Experiment Design Agent with validation error feedback.
  4. **Experiment Execution -> Evaluation:** Even if the experiment fails after 1 retry (e.g., dataset download error), the graph routes to **Evaluation** and **Report Generation** with `experiment_status="failed"` so the user still receives a complete literature review and gap analysis rather than losing all work.

---

## 8. Data Flow Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as Developer / Researcher
    participant UI as React Frontend
    participant API as FastAPI Server
    participant LG as LangGraph Orchestrator
    participant Academic as arXiv / S2 / OpenAlex / Crossref
    participant Gemini as Google Gemini API
    participant Vector as FAISS + HF Embeddings
    participant DB as SQLite Database
    participant Sandbox as Docker ML Sandbox

    User->>UI: Submit Research Question
    UI->>API: POST /api/runs
    API->>DB: Insert run (status=queued)
    API-->>UI: 202 Accepted {run_id}
    UI->>API: GET /api/runs/{run_id}/stream (SSE)

    API->>LG: Start Graph Execution(run_id)
    LG->>Gemini: [Planner] Decompose question -> queries
    LG->>Academic: [Search] Query OpenAlex -> S2 -> arXiv -> Crossref
    Academic-->>LG: Candidate papers + metadata + OA PDF URLs
    LG->>DB: Persist verified paper metadata & URLs

    loop For each selected paper (max 10-15)
        LG->>LG: [Extraction] Download PDF -> PyMuPDF -> Section Chunks
        LG->>Vector: Embed chunks (bge-small-en-v1.5) -> FAISS index
        LG->>Gemini: Extract methodology, equations, datasets, results, limitations
        LG->>DB: Save extracted JSON + extraction_source
    end

    LG->>Vector: [Analysis & Gap] Retrieve top-k relevant chunks
    LG->>Gemini: Build comparison matrix, math intuition & gap hypotheses
    LG->>DB: Save analysis, unsupported claims & gap report

    LG->>Gemini: [Experiment Design] Pick template, dataset, baseline & proposed config
    LG->>LG: Validate ExperimentSpec (Pydantic + Whitelist)
    LG->>Sandbox: [Execution Module] Run container with ExperimentSpec + seed
    Sandbox-->>LG: Return metrics.json (baseline vs proposed, runtime, seed)
    LG->>DB: Persist ExperimentResult

    LG->>LG: [Evaluation] Deterministic delta math + bias guard
    LG->>Gemini: Interpret verdict (supported / refuted / inconclusive)
    LG->>Gemini: [Report Gen] Synthesize Markdown report with [Px] citations
    LG->>LG: Audit all [Px] citations against SQLite
    LG->>DB: Save FinalReport (status=completed)
    API-->>UI: SSE event: run_completed
    UI->>API: GET /api/runs/{run_id}/report
```

---

## 9. Technology Stack with Reasons

| Layer | Choice | Why Chosen (Especially for Solo Dev + GTX 1650 4 GB VRAM) |
|---|---|---|
| **Language** | Python 3.11+ | First-class ecosystem for LangGraph, FastAPI, PyTorch, scikit-learn, FAISS, and PDF tooling. |
| **Primary Reasoning LLM** | Google Gemini API (`gemini-2.5-flash` for extraction/bulk tasks, `gemini-2.5-pro` for gap synthesis/report) | Offloads multi-billion parameter reasoning to Google AI Studio so local 4 GB VRAM is never exhausted by local LLMs. Native JSON structured outputs reduce parsing bugs. |
| **Agent Orchestration** | LangGraph + `langgraph-checkpoint-sqlite` | Explicit state machine prevents infinite loops, enables deterministic routing, and supports pausing/resuming failed runs via SQLite checkpoints. |
| **Embeddings** | Hugging Face `BAAI/bge-small-en-v1.5` (384-dim, ~130 MB) via `sentence-transformers` | Tiny footprint; runs in <500 MB VRAM or smoothly on Ryzen 7 CPU, leaving GPU free if needed for PyTorch experiments. High retrieval accuracy on MTEB benchmarks. |
| **Vector Store** | FAISS (`faiss-cpu`) | Zero-server, in-process C++ vector search persisted as local `.index` files. `faiss-cpu` avoids CUDA version conflicts on Windows and handles 10k–100k chunks in milliseconds. |
| **Backend API** | FastAPI + Pydantic v2 + Uvicorn | Async support, automatic OpenAPI docs (`/docs`), native SSE streaming, and strict schema validation for agent outputs and API payloads. |
| **Frontend** | React 19 + TypeScript + Vite + Tailwind CSS | Fast SPA development, type-safe API integration, clean multi-pane workspace (paper table, metric charts, Markdown + KaTeX math rendering). |
| **ML Experimentation** | scikit-learn + PyTorch (CPU / CUDA 4 GB capped) + OpenML/HF Datasets | scikit-learn covers fast, deterministic tabular baselines on Ryzen 7; PyTorch handles lightweight neural architectures (MLPs, small CNNs, LoRA/frozen-backbone probes) within 4 GB VRAM. |
| **Database** | SQLite (MVP) -> PostgreSQL (Upgrade) via SQLAlchemy 2.0 / Alembic | Zero-configuration single-file persistence for MVP; SQLAlchemy ORM + Alembic migrations allow clean migration to PostgreSQL later without rewriting business logic. |
| **PDF Parsing** | PyMuPDF (`fitz`) + regex/heuristic section splitter (MVP); GROBID Docker optional (Advanced) | PyMuPDF is pure wheel-installable on Windows, fast, and requires zero external Java services for MVP. |
| **Deployment** | Docker & Docker Compose (WSL2 backend on Windows) | Isolates the Experiment Execution Sandbox (`--network=none`, memory/CPU limits) from the host Windows OS and standardizes environment setup. |

---

## 10. API Design

Base URL: `/api/v1`

### 10.1 Endpoints

| Method | Path | Purpose | Request / Query | Response |
|---|---|---|---|---|
| `POST` | `/runs` | Start a new autonomous research run | `{ "question": str, "max_papers": int (3-15), "allow_experiments": bool, "compute_budget_sec": int }` | `202 Accepted`: `{ "run_id": str, "status": "queued" }` |
| `GET` | `/runs` | List past research runs | `?limit=20&offset=0` | `200 OK`: `{ "runs": RunSummary[] }` |
| `GET` | `/runs/{run_id}` | Get full run status, current stage, and errors | — | `200 OK`: `RunDetail` |
| `GET` | `/runs/{run_id}/stream` | Real-time progress stream (SSE) | — | `text/event-stream` events: `stage_started`, `paper_extracted`, `experiment_completed`, `run_completed`, `run_failed` |
| `POST` | `/runs/{run_id}/cancel` | Gracefully cancel an in-progress run | — | `200 OK`: `{ "run_id": str, "status": "cancelled" }` |
| `GET` | `/runs/{run_id}/papers` | List retrieved & extracted papers for a run | `?source_type=all\|full_pdf\|abstract_only` | `200 OK`: `{ "papers": ExtractedPaperSummary[] }` |
| `GET` | `/runs/{run_id}/papers/{paper_id}` | Inspect single paper metadata, chunks, equations | — | `200 OK`: `ExtractedPaperDetail` |
| `GET` | `/runs/{run_id}/analysis` | Get comparison matrix, unsupported claims, & gaps | — | `200 OK`: `{ "analysis": AnalysisSynthesis, "gaps": GapReport }` |
| `GET` | `/runs/{run_id}/experiments` | Get experiment specs, configs, seeds, and results | — | `200 OK`: `{ "experiments": ExperimentRecord[] }` |
| `GET` | `/runs/{run_id}/report` | Get final report Markdown + citation audit status | `?format=json\|markdown` | `200 OK`: `FinalReport` or raw `text/markdown` |
| `GET` | `/health` | Check DB, FAISS, Sandbox Docker availability, Gemini key presence | — | `200 OK`: `{ "status": "healthy", "sandbox_ready": bool }` |

### 10.2 Example `POST /api/v1/runs` Payload & SSE Event

```json
// Request: POST /api/v1/runs
{
  "question": "How do focal loss and SMOTE compare for credit card fraud classification under severe class imbalance?",
  "max_papers": 8,
  "allow_experiments": true,
  "compute_budget_sec": 180
}
```

```text
// SSE Event Stream: GET /api/v1/runs/run_9f2a1c/stream
event: stage_started
data: {"stage": "paper_extraction", "progress": 35, "message": "Extracting paper 4 of 8 (PyMuPDF + Gemini)"}

event: experiment_completed
data: {"stage": "evaluation", "progress": 82, "baseline_f1": 0.741, "proposed_f1": 0.793, "seed": 42}
```

---

## 11. Database Schema

Using **SQLAlchemy 2.0** models compatible with both **SQLite** (MVP) and **PostgreSQL** (future upgrade). JSON columns use SQLAlchemy `JSON` type (stored as `TEXT` in SQLite, `JSONB` in PostgreSQL).

```sql
-- 1. Research Runs
CREATE TABLE research_runs (
    id TEXT PRIMARY KEY,                      -- UUID
    question TEXT NOT NULL,
    status TEXT NOT NULL,                     -- queued | running | completed | partial_completed | failed | cancelled
    current_stage TEXT NOT NULL,
    plan_json TEXT,                           -- Serialized ResearchPlan
    error_log_json TEXT,                      -- List of non-fatal warnings/errors
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP
);

-- 2. Canonical Papers (deduplicated across runs)
CREATE TABLE papers (
    id TEXT PRIMARY KEY,                      -- Deterministic hash of DOI or arXiv ID or normalized title
    title TEXT NOT NULL,
    authors_json TEXT NOT NULL,               -- JSON array of strings
    year INTEGER,
    venue TEXT,
    doi TEXT UNIQUE,
    arxiv_id TEXT UNIQUE,
    openalex_id TEXT,
    semantic_scholar_id TEXT,
    source_provider TEXT NOT NULL,            -- openalex | semantic_scholar | arxiv | crossref
    source_url TEXT NOT NULL,                 -- Canonical landing URL
    pdf_url TEXT,
    local_pdf_path TEXT,
    abstract TEXT,
    citation_count INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 3. Run-Paper Association + Run-Specific Structured Extraction
CREATE TABLE run_papers (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES research_runs(id) ON DELETE CASCADE,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    relevance_score REAL,
    extraction_source TEXT NOT NULL,          -- full_pdf | abstract_only | failed
    methodology TEXT,
    equations_json TEXT,                      -- [{"latex": "...", "explanation": "...", "chunk_id": "..."}]
    datasets_json TEXT,                       -- JSON array
    published_results_json TEXT,              -- JSON array (strictly labeled as published)
    limitations_json TEXT,                    -- JSON array
    references_count INTEGER,
    UNIQUE(run_id, paper_id)
);

-- 4. Text Chunks (maps FAISS vector IDs back to exact text & paper provenance)
CREATE TABLE paper_chunks (
    id TEXT PRIMARY KEY,                      -- e.g., "paperId_chunk_004"
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    faiss_vector_id INTEGER NOT NULL,         -- Integer ID inside FAISS IndexIDMap
    section_name TEXT NOT NULL,               -- abstract | introduction | methodology | results | limitations | other
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL
);

-- 5. Analysis & Gap Reports
CREATE TABLE research_analyses (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE REFERENCES research_runs(id) ON DELETE CASCADE,
    comparison_matrix_json TEXT NOT NULL,
    consensus_findings_json TEXT NOT NULL,
    unsupported_claims_json TEXT NOT NULL,
    identified_gaps_json TEXT NOT NULL,       -- Each gap includes supporting_paper_ids[]
    proposed_directions_json TEXT NOT NULL,
    selected_hypothesis TEXT
);

-- 6. Experiments (Strictly separated from published results)
CREATE TABLE experiments (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES research_runs(id) ON DELETE CASCADE,
    template_id TEXT NOT NULL,                -- e.g., "tabular_imbalance_clf"
    dataset_name TEXT NOT NULL,
    dataset_source TEXT NOT NULL,             -- e.g., "openml:credit-g" or "sklearn:breast_cancer"
    model_architecture TEXT NOT NULL,
    training_config_json TEXT NOT NULL,       -- Hyperparameters, optimizer, epochs, batch_size
    random_seed INTEGER NOT NULL,
    baseline_results_json TEXT,               -- {"f1": 0.74, "roc_auc": 0.91}
    proposed_results_json TEXT,               -- {"f1": 0.79, "roc_auc": 0.94}
    evaluation_verdict TEXT,                  -- supported | refuted | inconclusive | failed
    execution_time_sec REAL,
    status TEXT NOT NULL,                     -- pending | running | completed | failed
    stdout_log_path TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 7. Final Reports
CREATE TABLE reports (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE REFERENCES research_runs(id) ON DELETE CASCADE,
    markdown_content TEXT NOT NULL,
    bibliography_json TEXT NOT NULL,
    citation_audit_passed BOOLEAN NOT NULL,
    flagged_claims_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

---

## 12. Research Paper Ingestion Pipeline

### 12.1 Source Priority Order & Rationale
The Paper Search Agent queries academic APIs in this exact order:

1. **Priority 1 — OpenAlex API:**
   - *Why first:* Completely free, generous rate limits (100k requests/day with polite email `mailto:` header), clean structured JSON, includes open-access PDF links (`best_oa_location`), citation counts, concepts, and Crossref/arXiv IDs.
2. **Priority 2 — arXiv API:**
   - *Why second:* Essential for recent AI/ML preprints that may not yet have high citation counts in OpenAlex. Guarantees free, direct, reliable PDF downloads (`https://arxiv.org/pdf/{id}.pdf`) without publisher bot-blocking.
3. **Priority 3 — Semantic Scholar (S2) Academic Graph API:**
   - *Why third:* Provides high-quality ML-specific semantic search, TL;DR summaries, influential citation counts, and open-access PDF links. Used third because unauthenticated rate limits are stricter (requires polite throttling; free API key recommended).
4. **Priority 4 — Crossref API (Metadata & DOI Verification Fallback):**
   - *Why fourth:* Not ideal for semantic topic search, but authoritative for resolving DOIs, verifying exact publication years, author lists, and journal/conference metadata when validating citations.

### 12.2 Ingestion Steps
1. **Query Execution & Rate Limiting:** Async `httpx` client with `tenacity` exponential backoff and per-provider token buckets (e.g., 1 req / 3s for arXiv per guidelines).
2. **Deduplication:** Normalize titles (lowercase, strip punctuation) and match on `doi` -> `arxiv_id` -> `fuzzy_title_ratio >= 0.95`. Merge metadata so the richest record (e.g., S2 citation count + arXiv PDF URL) is retained.
3. **PDF Fetch (Bounded):** Attempt download with 15-second timeout and 25 MB max file size cap. Verify `Content-Type: application/pdf` and magic bytes `%PDF`.
4. **Text & Equation Parsing (PyMuPDF):**
   - Extract text page-by-page, preserving reading order (`sort=True`).
   - Identify section headers via regex heuristics (`Abstract`, `Introduction`, `Related Work`, `Method`/`Approach`, `Experiments`/`Results`, `Limitations`/`Conclusion`, `References`).
   - Flag math-heavy blocks (LaTeX-like symbols, equation numbering `(1)`, `(2)`) so they remain intact inside chunks rather than split mid-equation.
5. **Graceful Degradation (Unavailable PDFs):**
   - If PDF download returns `403`/`404` or exceeds size limits, **never fabricate**. Log `extraction_source="abstract_only"`, index the verified abstract, and restrict extraction strictly to what is stated in the abstract.

---

## 13. Vector Database Design

- **Index Engine:** `faiss-cpu` using `faiss.IndexIDMap(faiss.IndexFlatIP(384))`.
  - *Why `IndexFlatIP`?* On normalized `bge-small-en-v1.5` vectors, inner product equals cosine similarity. For a solo developer's workspace of 500–20,000 chunks across runs, exact `IndexFlatIP` takes `<5 ms` per query, requires zero training/centroid tuning, and guarantees 100% recall.
  - *Upgrade Path:* Switch to `IndexIVFFlat` if local corpus exceeds 100,000 chunks, or `pgvector` upon PostgreSQL migration.
- **Persistence Strategy:**
  - Store one global FAISS index (`/data/faiss/papers.index`) paired with the `paper_chunks` table in SQLite (`faiss_vector_id` maps directly to `paper_chunks.faiss_vector_id`).
  - Filter by `run_id` at retrieval time: retrieve top-$N$ ($N=40$) candidates from FAISS, join against `run_papers` in SQLite for the active `run_id`, then re-rank top-$K$ ($K=8$–$12$).
- **Chunking Strategy:**
  - Section-aware sliding window: **450 tokens** target size, **60 tokens** overlap.
  - Prefix each chunk before embedding with metadata context (not stored in raw display text, only embedded): `"[Paper: {title} | Section: {section_name}] {chunk_text}"` — this dramatically improves retrieval of methodology vs. results chunks.
- **Hybrid Retrieval (MVP Enhancement):**
  - Combine FAISS dense score ($0.7$ weight) with lightweight SQLite FTS5 BM25 keyword score ($0.3$ weight) so exact dataset names (`CIFAR-10`, `CIC-IDS2017`) and loss functions (`Focal Loss`) match accurately alongside semantic concepts.

---

## 14. Research Gap Detection Approach

Naive LLM "gap detection" often produces generic clichés (*"more data is needed"*). ResearchMind AI enforces an **Evidence-Grounded Comparison & Gap Pipeline**:

1. **Structured Dimension Matrix:** For all extracted papers in a run, the Research Analysis Agent populates a normalized table across 6 dimensions:
   - `Task & Dataset` | `Model Architecture` | `Baseline(s) Used` | `Key Metrics` | `Compute/Hardware Assumptions` | `Explicitly Stated Limitations`
2. **Evidence Clustering (3 Gap Categories):**
   - **Category A — Limitation Clusters:** Group recurring explicit limitations across $\ge 2$ papers (e.g., `[P2]` and `[P5]` both note degraded performance on minority classes or high GPU memory usage).
   - **Category B — Missing Baseline / Contradiction Detection:** Identify cases where Paper A claims method X outperforms Y on dataset D1, while Paper B shows instability on D2, or where no paper compares against a simple regularized baseline.
   - **Category C — Constraint Mismatch:** Highlight assumptions incompatible with practical constraints (e.g., all papers require $>16\text{ GB}$ VRAM or large labeled datasets, leaving low-resource/tabular regimes untested).
3. **Claim Verification & Feasibility Filter:**
   - Every proposed gap MUST include `supporting_paper_ids[]` and `evidence_excerpts[]`.
   - Any gap lacking $\ge 1$ direct paper reference is discarded by a deterministic validator.
   - The Gap Agent scores candidate research directions on **Local Testability (1–5)** so the Experiment Design Agent selects a hypothesis that can genuinely be tested on a small dataset within 180 seconds.

---

## 15. Experiment Execution Architecture

### 15.1 Core Security Rule: Zero Arbitrary Host Code Execution
The system **never** passes raw LLM-generated Python strings to `exec()`, `eval()`, or host `subprocess.run()`.

### 15.2 Parameterized Template Runner (MVP) + Sandboxed Docker Execution
Instead of writing arbitrary scripts, the **Experiment Design Agent** outputs a strict JSON `ExperimentSpec` targeting one of **4 audited, version-controlled Python runner templates** stored inside `/sandbox_runner/templates/`:

1. `tabular_classification.py`: scikit-learn / LightGBM / PyTorch MLP (`StandardScaler`, `StratifiedKFold`, SMOTE / class weights / Focal Loss variants).
2. `tabular_regression.py`: scikit-learn Ridge, RandomForest, GradientBoosting, PyTorch MLP (`RMSE`, `MAE`, `R²`).
3. `lightweight_text_classification.py`: TF-IDF + LogisticRegression/LinearSVC baseline vs. frozen Hugging Face encoder (`all-MiniLM-L6-v2` or `DistilBERT` feature extraction) + PyTorch linear/MLP head (fits easily in `<2 GB` VRAM).
4. `small_vision_classification.py`: Lightweight CNN / frozen `MobileNetV3-Small` linear probe on small datasets (e.g., `FashionMNIST`, `Digits`, `CIFAR-10` subset) with strict batch size caps (`<= 64`) for GTX 1650 (4 GB VRAM).

### 15.3 Dataset Whitelist & Provenance
Datasets are fetched exclusively via verified loaders (`sklearn.datasets`, `openml`, `torchvision`, or pre-approved Hugging Face datasets under 50 MB / 50k rows) to avoid malicious pickle files or multi-gigabyte downloads.

### 15.4 Sandbox Container Isolation
```text
Host (FastAPI) --[writes config.json to /shared/runs/{run_id}/]--> Docker Sandbox Container
  Container flags:
    --network none               (no internet access during execution; dataset pre-fetched & checksummed by host)
    --cpus="4.0"                 (leaves 4+ Ryzen threads free for Windows/UI)
    --memory="4g"                (prevents host RAM exhaustion)
    --pids-limit=64              (prevents fork bombs)
    --read-only                  (mounted templates read-only; only /output writable)
    --timeout 180s               (hard kill on hang)
```
Inside the container, the runner enforces:
- `random.seed(seed)`, `np.random.seed(seed)`, `torch.manual_seed(seed)`, `torch.use_deterministic_algorithms(True, warn_only=True)`
- Writes structured `metrics.json` containing: `dataset_name`, `dataset_source`, `model_architecture`, `training_config`, `evaluation_metrics`, `baseline_results`, `proposed_results`, `execution_time_sec`, and `seed`.

---

## 16. Evaluation Methodology

Evaluation covers two distinct layers: **Scientific Experiment Evaluation** and **System/Pipeline Quality Evaluation**.

### 16.1 Experimental Evaluation (Inside Workflow)
- **Proper Splits & Leakage Prevention:** All preprocessing (`StandardScaler`, `TF-IDF`, `SMOTE`) is strictly wrapped inside `sklearn.pipeline.Pipeline` / `imblearn.pipeline.Pipeline` fit *only* on training folds.
- **Multi-Fold / Multi-Seed Validation:** Runs 5-fold Stratified Cross-Validation (for tabular/sklearn templates) or 3-seed averaging (for fast PyTorch templates) to compute **mean ± standard deviation** rather than single lucky splits.
- **Paired Baseline Comparison:** Baseline and Proposed models run on the **exact same data splits and random seed**.
- **Deterministic Verdict Guardrails:**
  - `supported`: Primary metric improves beyond baseline by $> 1\text{ standard deviation}$ (or $> 1\%$ absolute when std unavailable) without catastrophic degradation on secondary metrics/latency.
  - `inconclusive`: Difference is within $\pm 1\text{ std}$ noise band.
  - `refuted`: Proposed method performs equal to or worse than baseline.
  - The Evaluation Agent is programmatically blocked from writing *"outperforms"* if `delta <= 0`.

### 16.2 Pipeline Reliability Evaluation (Developer Benchmarks)
- **Citation Precision:** `% of inline citations [Px] in final report that resolve to real SQLite papers AND match the cited claim in the source chunk`. Target: **100% resolvable**, **>95% semantic faithfulness**.
- **Extraction Completeness:** `% of full-PDF papers yielding valid methodology, dataset, and limitation JSON`.
- **Reproducibility Rate:** Re-running the same `ExperimentSpec` + `seed` produces identical metrics within floating-point tolerance (`< 1e-4`).

---

## 17. Security and Reliability Considerations

1. **Prompt Injection from Untrusted PDFs:** Academic PDFs can contain adversarial or accidental instruction-like text. Mitigations:
   - Wrap paper text inside explicit XML delimiters (`<paper_excerpt id="...">...</paper_excerpt>`) with system prompts instructing Gemini to treat content strictly as untrusted data.
   - Never allow extracted paper text to directly set file paths, shell arguments, or dataset URLs.
2. **API Key & Secret Hygiene:**
   - `GEMINI_API_KEY` and optional `SEMANTIC_SCHOLAR_API_KEY` reside strictly in `.env` on the backend; never exposed to React client bundles or logged in error traces.
3. **Bounded Loops & Cost Guardrails:**
   - Hard caps per run: max `15` papers downloaded, max `30` Gemini API calls per run, max `2` retries per node, `recursion_limit=25`, experiment timeout `180s`.
   - Pre-flight token estimator trims oversized PDF appendices/references before sending chunks to Gemini.
4. **Failure Resilience:**
   - LangGraph SQLite checkpointing allows resuming an interrupted run from the last completed node instead of re-spending Gemini tokens.
   - Network failures in Academic APIs or PDF downloads degrade gracefully (`abstract_only`) rather than aborting the entire pipeline.

---

## 18. Folder Structure

```text
researchmind-ai/
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI entry point & lifespan hooks
│   │   ├── config.py                   # Pydantic Settings (.env loader, hardware caps)
│   │   ├── api/
│   │   │   ├── routes_runs.py          # POST /runs, GET /runs, SSE /stream
│   │   │   ├── routes_papers.py        # Paper & chunk inspection endpoints
│   │   │   └── routes_reports.py       # Report export & experiment endpoints
│   │   ├── graph/
│   │   │   ├── state.py                # ResearchState TypedDict & Pydantic schemas
│   │   │   ├── workflow.py             # LangGraph StateGraph nodes & conditional edges
│   │   │   └── nodes/
│   │   │       ├── planner.py          # 1. Research Planner Agent
│   │   │       ├── search.py           # 2. Paper Search Agent (API clients)
│   │   │       ├── extractor.py        # 3. Paper Extraction Agent
│   │   │       ├── analyzer.py         # 4. Research Analysis Agent
│   │   │       ├── gap_detector.py     # 5. Research Gap Analysis Agent
│   │   │       ├── exp_designer.py     # 6. Experiment Design Agent
│   │   │       ├── exp_executor.py     # 7. Experiment Execution Module (Docker bridge)
│   │   │       ├── evaluator.py        # 8. Evaluation Agent
│   │   │       └── reporter.py         # 9. Report Generation Agent + Citation Auditor
│   │   ├── services/
│   │   │   ├── academic_clients.py     # OpenAlex, arXiv, Semantic Scholar, Crossref
│   │   │   ├── pdf_parser.py           # PyMuPDF text/section/equation parser
│   │   │   ├── vector_store.py         # FAISS + HuggingFace bge-small-en-v1.5
│   │   │   ├── gemini_client.py        # Google GenAI SDK wrapper + retry + token budget
│   │   │   └── citation_auditor.py     # Deterministic claim & citation verifier
│   │   └── db/
│   │       ├── database.py             # SQLAlchemy engine (SQLite / Postgres)
│   │       ├── models.py               # ORM tables
│   │       └── migrations/             # Alembic migrations
│   ├── tests/
│   │   ├── unit/
│   │   ├── integration/
│   │   └── fixtures/                   # Mock academic JSONs & sample PDFs
│   ├── pyproject.toml
│   └── Dockerfile
├── sandbox_runner/
│   ├── Dockerfile                      # Lightweight Python + PyTorch + scikit-learn image
│   ├── entrypoint.py                   # Reads ExperimentSpec, dispatches template, writes metrics.json
│   └── templates/
│       ├── tabular_classification.py
│       ├── tabular_regression.py
│       ├── lightweight_text_cls.py
│       └── small_vision_cls.py
├── frontend/
│   ├── src/
│   │   ├── api/                        # Typed fetch + SSE hooks
│   │   ├── components/
│   │   │   ├── QueryForm.tsx
│   │   │   ├── PipelineStepper.tsx
│   │   │   ├── PaperMatrix.tsx
│   │   │   ├── ExperimentDashboard.tsx
│   │   │   └── ReportViewer.tsx        # Markdown + KaTeX + clickable [Px] citations
│   │   └── App.tsx
│   ├── package.json
│   └── Dockerfile
├── data/                               # Git-ignored runtime artifacts
│   ├── researchmind.db                 # SQLite database
│   ├── faiss/                          # FAISS index files
│   ├── pdfs/                           # Cached open-access PDFs
│   └── experiments/                    # Per-run config.json & metrics.json
├── docker-compose.yml
├── .env.example
└── ARCHITECTURE.md
```

---

## 19. Development Phases

Designed specifically for a **beginner-to-intermediate developer** building step by step:

- **Phase 1: Core Infrastructure & Paper Ingestion (Week 1–2)**
  - Set up FastAPI skeleton, SQLite SQLAlchemy models, and Google Gemini SDK wrapper.
  - Implement OpenAlex + arXiv search clients, deduplication, and PyMuPDF PDF parser.
  - *Milestone:* CLI/API script takes a query, fetches 5 real papers, extracts clean sections, and stores them in SQLite.
- **Phase 2: Vector Store & Structured Extraction (Week 3)**
  - Add `BAAI/bge-small-en-v1.5` + `faiss-cpu` indexing and hybrid search.
  - Build Paper Extraction Agent (methodology, equations, datasets, results, limitations) with `abstract_only` fallback.
  - *Milestone:* Query FAISS for "class imbalance limitations" and get grounded paper chunks with exact IDs.
- **Phase 3: LangGraph Synthesis & Gap Detection (Week 4)**
  - Wire Research Planner, Analysis, and Gap Analysis nodes in LangGraph with SQLite checkpointing and SSE progress events.
  - *Milestone:* End-to-end literature synthesis + gap detection persisted in DB with zero unverified citations.
- **Phase 4: Sandboxed Experiment Engine & Evaluation (Week 5–6)**
  - Build `sandbox_runner` Docker image and start with 2 templates (`tabular_classification`, `lightweight_text_cls`).
  - Implement Experiment Design Agent, Docker execution bridge, deterministic Evaluation Agent, and Report Generation Agent + Citation Auditor.
  - *Milestone:* Full autonomous run produces a verified report with a real executed baseline vs. proposed experiment.
- **Phase 5: React Frontend & Polish (Week 7–8)**
  - Build React UI: query console, live LangGraph stage stepper, paper comparison table, experiment metrics comparison chart, and Markdown+KaTeX report viewer.
  - Add unit/integration tests, Docker Compose packaging, and documentation.

---

## 20. MVP Scope

To ensure the project ships cleanly without over-engineering, **MVP v1.0** includes:
- **Single-user local deployment** using SQLite + `faiss-cpu` + local Docker Compose.
- **Academic APIs:** OpenAlex + arXiv (with Crossref DOI verification); Semantic Scholar optional if API key added.
- **PDF Parsing:** PyMuPDF section extraction + Gemini structured extraction (`abstract_only` fallback on failures).
- **2 Experiment Templates:** `tabular_classification.py` (scikit-learn/PyTorch MLP) and `lightweight_text_cls.py` (TF-IDF vs. frozen MiniLM probe) using built-in/OpenML/HF datasets (`<= 50 MB`).
- **Automated Report:** Markdown export with inline `[Px]` citations, clear separation of *Literature* vs. *Experiment* sections, and deterministic Citation Auditor.
- **React UI:** Clean 4-tab view (Live Progress, Papers & Matrix, Experiment Metrics, Final Report).

---

## 21. Advanced Features (Post-MVP Roadmap)

Once MVP v1.0 is stable and tested, add incrementally:
1. **GROBID / Nougat Integration:** Dedicated Docker container for superior LaTeX equation and multi-column table parsing from complex PDFs.
2. **PostgreSQL + `pgvector` Migration:** Replace SQLite + local FAISS file for multi-user concurrency and transactional vector + relational queries via Alembic.
3. **Human-in-the-Loop (HITL) LangGraph Interrupts:** Pause the graph after *Gap Analysis* or *Experiment Design* so the user can approve, edit hyperparameters, or pick a different hypothesis before running compute.
4. **Citation Graph Snowballing:** Traverse 1-hop backward/forward citations in OpenAlex/Semantic Scholar to discover foundational seminal papers missed by keyword search.
5. **Restricted AST-Checked Custom Experiment Mode:** Allow LLM-generated PyTorch model subclasses validated via Python `ast` whitelist (no `os`, `sys`, `subprocess`, `open`, `socket`) inside the network-disabled Docker sandbox.
6. **Multi-Run Memory & Benchmark Leaderboard:** Compare newly tested methods across historical runs on standard datasets.

---

## 22. Testing Strategy

1. **Unit Tests (`pytest`):**
   - Test deduplication logic, PyMuPDF section splitting, Pydantic schema validation (`ExperimentSpec`), deterministic delta math in Evaluation Agent, and Citation Auditor regex/DB checks.
   - Mock Gemini API and Academic APIs with recorded JSON fixtures so tests run offline in `<5 seconds`.
2. **Integration Tests:**
   - Test full `LangGraph` execution using a mock Gemini client + 3 local sample PDFs to verify state transitions, bounded retry termination, and `abstract_only` fallback when PDF fetch fails.
3. **Sandbox Security & Reproducibility Tests:**
   - Verify the sandbox container blocks outbound network calls (`--network=none`), enforces the 180s timeout, rejects unwhitelisted dataset names, and produces identical metrics across two consecutive runs with `seed=42`.
4. **Frontend Tests:**
   - Vitest component tests for SSE state updates and citation link rendering; manual end-to-end verification of `POST /runs` -> Report Export.

---

## 23. Deployment Strategy

### 23.1 Local Development (Windows 11 + WSL2)
- **Prerequisites:** Python 3.11+, Node.js 20+, Docker Desktop (WSL2 backend + NVIDIA Container Toolkit optional if using GPU inside sandbox; CPU works out-of-the-box for MVP).
- **Dev Workflow:** Run FastAPI (`uvicorn app.main:app --reload`) and React (`npm run dev`) natively on Windows/WSL2 for rapid debugging, while invoking the pre-built `researchmind-sandbox:latest` image via Docker CLI/SDK for experiment isolation.

### 23.2 Containerized Deployment (`docker-compose.yml`)
- **Services:**
  - `backend` (FastAPI + LangGraph + FAISS + SQLite volume mount `/data`)
  - `frontend` (Nginx serving built React static bundle, proxying `/api` to `backend`)
  - `sandbox` (Pre-pulled/built image invoked dynamically per experiment by `exp_executor.py` with `--network=none`, `--cpus`, `--memory` caps)
- **PostgreSQL Upgrade Path:** Add a `postgres` service (`pgvector/pgvector:pg16`) to `docker-compose.yml`, swap `DATABASE_URL` in `.env` from `sqlite:///./data/researchmind.db` to `postgresql+psycopg://...`, and run `alembic upgrade head`.

---

## 24. Expected Technical Challenges & Mitigations

| Challenge | Impact on Windows / GTX 1650 Setup | Concrete Mitigation |
|---|---|---|
| **GTX 1650 4 GB VRAM OOM** | Loading local LLMs, embeddings, and PyTorch models simultaneously crashes CUDA. | Run **zero local LLMs** (use Gemini API). Run `bge-small-en-v1.5` embeddings on CPU (`~15 ms/chunk`) or unload before PyTorch sandbox runs. Cap sandbox batch sizes (`<= 64`) and fallback cleanly to Ryzen 7 CPU. |
| **Noisy PDF Math & Multi-Column Text** | PyMuPDF can jumble two-column papers or mangle complex symbols. | Use `page.get_text("blocks", sort=True)` column heuristics for MVP; keep abstract + raw text chunks inspectable in UI; add GROBID in Phase 2. |
| **Academic API Rate Limits / Missing PDFs** | arXiv / S2 `429` errors or publisher `403` blocks break naive pipelines. | Prioritize OpenAlex + arXiv; implement token-bucket rate limiting + `tenacity` backoff; treat missing PDFs as expected via `abstract_only` mode. |
| **LLM Hallucinated Citations or Metric Spin** | Gemini might invent `[P99]` or claim a `-0.2%` drop is "promising". | Mandatory Pydantic structured outputs + deterministic `citation_auditor.py` + deterministic numeric comparison guard before report generation. |
| **Docker-in-Docker Complexity on Windows** | Calling Docker from inside a containerized backend requires mounting `/var/run/docker.sock`. | During local MVP dev, run FastAPI directly on host/WSL2 calling Docker Desktop cleanly; in Compose production, mount Docker socket with strict image/command allowlists. |

---

## 25. Resume-Worthy Measurable Outcomes

Once built and benchmarked across 5–10 real ML research questions, you can quantify concrete engineering metrics on your resume and GitHub README:

1. **Citation Grounding Accuracy:** *"Engineered a deterministic citation-auditing pipeline with FAISS (`bge-small-en-v1.5`) and SQLite provenance, achieving **100% verifiable citation resolution** and **0% fabricated paper metadata** across N end-to-end research runs."*
2. **Multi-Source Retrieval & Ingestion Throughput:** *"Built an async 4-source academic ingestion pipeline (OpenAlex, arXiv, Semantic Scholar, Crossref) with deduplication and PyMuPDF fallback parsing, ingesting and indexing 10+ papers per query in **<45 seconds**."*
3. **Safe, Reproducible Experiment Sandbox:** *"Designed a network-isolated Docker experiment runner (`--network=none`, capped CPU/RAM/VRAM) with fixed-seed PyTorch and scikit-learn templates, achieving **100% deterministic metric reproducibility** across repeated runs on a 4 GB VRAM GPU."*
4. **Reliability Under Failure:** *"Orchestrated a 9-node bounded LangGraph state machine with SQLite checkpointing and graceful `abstract_only` degradation, reducing pipeline failure rates on unavailable PDFs and API throttling to **<X%**."*
5. **End-to-End Latency & Token Efficiency:** *"Implemented section-aware RAG chunking and hybrid retrieval (FAISS + BM25), cutting Gemini context token usage per paper synthesis by **~60%** compared to full-PDF prompting."*
