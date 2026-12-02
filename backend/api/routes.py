"""FastAPI API routes for ResearchMind AI."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import defaultdict
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse

from backend.agents.state import AgentDeps
from backend.agents.workflow import build_research_workflow
from backend.config import get_settings
from backend.database.repository import ResearchRepository
from backend.models.schemas import CreateResearchRunRequest, ResearchDomain, StageLogEntry
from backend.services.academic_search import AcademicSearchService
from backend.services.gemini_client import GeminiService
from backend.services.pdf_processor import PDFProcessorService
from backend.services.report_exporter import export_markdown_to_pdf_bytes
from backend.services.vector_store import PaperVectorStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["research"])

_subscribers: dict[str, list[asyncio.Queue[str]]] = defaultdict(list)
_active_tasks: dict[str, asyncio.Task] = {}


def _emit_event(run_id: str, payload: dict) -> None:
    encoded = json.dumps(payload)
    for queue in list(_subscribers.get(run_id, [])):
        try:
            queue.put_nowait(encoded)
        except asyncio.QueueFull:
            pass


def _build_deps() -> AgentDeps:
    settings = get_settings()
    repo = ResearchRepository(settings.sqlite_path)
    return AgentDeps(
        repository=repo,
        gemini=GeminiService(api_key=settings.gemini_api_key, model=settings.gemini_model),
        search_service=AcademicSearchService(
            openalex_email=settings.openalex_email,
            semantic_scholar_api_key=settings.semantic_scholar_api_key,
        ),
        pdf_service=PDFProcessorService(settings.data_dir / "pdfs"),
        vector_store=PaperVectorStore(
            faiss_dir=settings.data_dir / "faiss",
            repository=repo,
            model_name=settings.embedding_model_name,
        ),
        experiments_dir=settings.data_dir / "experiments",
        experiment_timeout_sec=settings.experiment_timeout_sec,
        emit_event=_emit_event,
    )


async def _execute_run(run_id: str, req: CreateResearchRunRequest, deps: AgentDeps) -> None:
    try:
        workflow = build_research_workflow(deps)
        await workflow.ainvoke(
            {
                "run_id": run_id,
                "question": req.question,
                "domain": req.domain,
                "max_papers": req.max_papers,
                "run_experiment": req.run_experiment,
            },
            config={"recursion_limit": 25},
        )
    except Exception as exc:
        logger.exception("Research run %s failed: %s", run_id, exc)
        deps.repository.update_run_stage(
            run_id,
            status="failed",
            current_stage="failed",
            progress_pct=100,
            error_message=str(exc),
            completed=True,
            log_entry=StageLogEntry(stage="failed", status="failed", message=str(exc)),
        )
        _emit_event(run_id, {"stage": "failed", "progress": 100, "error": str(exc)})
    finally:
        _active_tasks.pop(run_id, None)


@router.get("/health")
def health_check() -> dict:
    settings = get_settings()
    key_configured = bool(settings.gemini_api_key and settings.gemini_api_key != "MY_GEMINI_API_KEY")
    return {
        "status": "ok",
        "backend": "fastapi",
        "gemini_configured": key_configured,
        "domains": [d.value for d in ResearchDomain],
    }


@router.get("/runs")
def list_runs(limit: int = Query(default=30, ge=1, le=100)) -> dict:
    settings = get_settings()
    repo = ResearchRepository(settings.sqlite_path)
    return {"runs": repo.list_runs(limit=limit)}


@router.post("/runs", status_code=202)
async def create_run(req: CreateResearchRunRequest) -> dict:
    settings = get_settings()
    if not settings.gemini_api_key or settings.gemini_api_key == "MY_GEMINI_API_KEY":
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is missing in environment configuration.")

    run_id = f"run_{uuid.uuid4().hex[:10]}"
    deps = _build_deps()
    deps.repository.create_run(
        run_id=run_id,
        question=req.question.strip(),
        domain=req.domain,
        max_papers=min(req.max_papers, settings.max_papers_per_run),
        run_experiment=req.run_experiment,
    )
    task = asyncio.create_task(_execute_run(run_id, req, deps))
    _active_tasks[run_id] = task
    return {"run_id": run_id, "status": "queued"}


@router.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    settings = get_settings()
    repo = ResearchRepository(settings.sqlite_path)
    session = repo.get_run(run_id)
    if not session:
        raise HTTPException(status_code=404, detail="Research run not found.")
    return session.model_dump(mode="json")


@router.delete("/runs/{run_id}")
def delete_run(run_id: str) -> dict:
    task = _active_tasks.get(run_id)
    if task and not task.done():
        task.cancel()
    settings = get_settings()
    repo = ResearchRepository(settings.sqlite_path)
    deleted = repo.delete_run(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Research run not found.")
    return {"deleted": True, "run_id": run_id}


@router.get("/runs/{run_id}/stream")
async def stream_run(run_id: str, request: Request) -> StreamingResponse:
    settings = get_settings()
    repo = ResearchRepository(settings.sqlite_path)
    if not repo.get_run(run_id):
        raise HTTPException(status_code=404, detail="Research run not found.")

    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=100)
    _subscribers[run_id].append(queue)

    async def event_generator() -> AsyncIterator[str]:
        try:
            current = repo.get_run(run_id)
            if current:
                yield f"data: {json.dumps({'stage': current.current_stage, 'progress': current.progress_pct, 'status': current.status})}\n\n"
                if current.status in {"completed", "failed", "cancelled"}:
                    return
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {msg}\n\n"
                    parsed = json.loads(msg)
                    if parsed.get("stage") in {"completed", "failed"}:
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            if queue in _subscribers.get(run_id, []):
                _subscribers[run_id].remove(queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/runs/{run_id}/report/export")
def export_report(run_id: str, format: str = Query(default="markdown", pattern="^(markdown|pdf)$")) -> Response:
    settings = get_settings()
    repo = ResearchRepository(settings.sqlite_path)
    session = repo.get_run(run_id)
    if not session or not session.report:
        raise HTTPException(status_code=404, detail="Report is not ready for this run.")

    if format == "markdown":
        return Response(
            content=session.report.markdown_content,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_report.md"'},
        )

    pdf_bytes = export_markdown_to_pdf_bytes(session.report.markdown_content, title=session.question[:80])
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_report.pdf"'},
    )


@router.get("/runs/{run_id}/chunks/search")
def search_run_chunks(run_id: str, q: str = Query(..., min_length=2), top_k: int = Query(default=6, ge=1, le=20)) -> dict:
    settings = get_settings()
    repo = ResearchRepository(settings.sqlite_path)
    session = repo.get_run(run_id)
    if not session:
        raise HTTPException(status_code=404, detail="Research run not found.")
    paper_ids = [p.paper_id for p in session.papers]
    if not paper_ids:
        return {"chunks": []}
    vector_store = PaperVectorStore(
        faiss_dir=settings.data_dir / "faiss",
        repository=repo,
        model_name=settings.embedding_model_name,
    )
    chunks = vector_store.search(q, paper_ids=paper_ids, top_k=top_k)
    return {"chunks": chunks}
