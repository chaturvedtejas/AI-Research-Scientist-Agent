# ResearchMind AI — REST & SSE API Reference

Base URL: `/api`

## Health & Configuration
- `GET /api/health` — Returns backend runtime status, whether `GEMINI_API_KEY` is configured, and supported research domains.

## Research Runs
- `GET /api/runs` — Lists historical research sessions ordered by `created_at DESC`.
- `POST /api/runs` — Starts a new autonomous research session.
  - Body: `{ "question": string, "domain": string, "max_papers": number (3-15), "run_experiment": boolean }`
  - Returns `202 Accepted`: `{ "run_id": string, "status": "queued" }`.
- `GET /api/runs/{run_id}` — Returns full `ResearchSessionDetail` including plan, retrieved papers, processed sections, analyses, comparison matrix, gaps, experiment design/results, report, and stage logs.
- `DELETE /api/runs/{run_id}` — Cancels any active task and deletes the run from SQLite.
- `GET /api/runs/{run_id}/stream` — Server-Sent Events (`text/event-stream`) emitting live stage updates and progress percentages.

## Grounded Retrieval & Export
- `GET /api/runs/{run_id}/chunks/search?q=...` — Searches indexed paper chunks stored for the run (FAISS cosine similarity in FastAPI backend; term scoring in Node preview).
- `GET /api/runs/{run_id}/report/export?format=markdown|pdf` — Downloads the final 10-section report as `.md` or `.pdf`.
