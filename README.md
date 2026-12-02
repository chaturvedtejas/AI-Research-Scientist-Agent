# ResearchMind AI — Autonomous AI Research Scientist

**ResearchMind AI** is a modular, evidence-grounded autonomous machine learning research assistant. Given a research question and domain, it plans a literature search, queries real academic APIs (**OpenAlex**, **arXiv**, and **Semantic Scholar**), downloads and parses open-access PDFs with page-number tracking, indexes chunks into **FAISS**, analyzes papers with **Google Gemini**, compares methodologies while guarding against incompatible metrics, identifies citation-backed research gaps, designs and runs controlled **scikit-learn / PyTorch** experiments, and exports a 10-section **Markdown / PDF** research report.

---

## Core Capabilities
1. **Multi-Source Paper Discovery:** Queries OpenAlex, arXiv, and Semantic Scholar, deduplicates by DOI / arXiv ID / title similarity, and ranks by relevance and citations. Never fabricates papers.
2. **PDF Processing & Grounded Retrieval:** Extracts `Abstract`, `Introduction`, `Related Work`, `Methodology`, `Equations`, `Experimental Setup`, `Results`, `Limitations`, `Conclusion`, and `References` with source page ranges, falling back gracefully to `abstract_only` when PDFs are restricted.
3. **Structured Gemini Analysis & Comparison:** Produces paper-linked analyses and cross-paper comparison matrices with explicit metric compatibility warnings.
4. **Evidence-Supported Gap Detection:** Separates observed literature evidence (`[P1]`, `[P2]`) from AI-generated hypotheses and drops ungrounded claims.
5. **Controlled ML Experiment Execution:** Executes audited, fixed-seed `scikit-learn` and `PyTorch` templates in an isolated subprocess (never executing arbitrary LLM-generated code on the host).
6. **Verified Reporting & Exports:** Generates 10-section reports with deterministic `[Px]` citation auditing and downloadable Markdown + PDF exports.

---

## Project Layout
```text
researchmind-ai/
├── backend/
│   ├── agents/           # LangGraph nodes (Planner -> Search -> Process -> Analyze -> Compare -> Gaps -> Design -> Execute -> Report)
│   ├── api/              # FastAPI REST & SSE endpoints
│   ├── database/         # SQLite schema & repository
│   ├── experiments/      # Controlled scikit-learn / PyTorch templates & isolated runner
│   ├── models/           # Pydantic v2 schemas
│   ├── services/         # OpenAlex/arXiv/S2 search, PyMuPDF parser, FAISS store, Gemini client, ReportLab exporter
│   ├── tests/            # pytest unit & integration tests
│   ├── config.py
│   ├── main.py
│   └── requirements.txt
├── frontend/             # Standalone React + Vite + Tailwind CSS workspace (proxies /api -> FastAPI :8000)
├── src/                  # Root Vite React workspace used by server.ts preview runtime
├── server.ts             # Express + Vite full-stack server for instant port-3000 runtime
├── docs/                 # Windows setup guide & API reference
├── ARCHITECTURE.md       # Complete 25-section technical architecture document
├── docker-compose.yml
└── .env.example
```

---

## Quick Start (Windows 11 / Local Development)

See [`docs/WINDOWS_SETUP.md`](docs/WINDOWS_SETUP.md) for full PowerShell instructions.

```powershell
# 1. Configure secrets
Copy-Item .env.example .env
# Add your GEMINI_API_KEY in .env

# 2. Start FastAPI + LangGraph Backend (Port 8000)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# 3. Start React Frontend (Port 5173)
cd frontend
npm install
npm run dev
```

### AI Studio / Node Full-Stack Preview (Port 3000)
```bash
npm install
npm run dev
```

---

## Running Tests
- **Python Backend (`pytest`):**
  ```bash
  pytest backend/tests
  ```
- **Pure-Python Experiment Runner (`unittest`):**
  ```bash
  python3 -m unittest backend/tests/test_preview_runner_unittest.py
  ```
- **Frontend TypeScript Check:**
  ```bash
  npm run lint && npm run build
  ```
