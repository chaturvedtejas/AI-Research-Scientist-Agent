"""Node 3: Paper Processing Agent (PDF Extraction & FAISS Indexing)."""

from __future__ import annotations

import logging

from backend.agents.state import AgentDeps, ResearchGraphState
from backend.models.schemas import ProcessedPaper, StageLogEntry

logger = logging.getLogger(__name__)


def make_processor_node(deps: AgentDeps):
    async def processor_node(state: ResearchGraphState) -> dict:
        run_id = state["run_id"]
        papers = state.get("papers", [])

        deps.repository.update_run_stage(
            run_id,
            current_stage="paper_processing",
            progress_pct=36,
            log_entry=StageLogEntry(
                stage="paper_processing",
                status="started",
                message=f"Downloading PDFs, extracting sections/equations, and indexing {len(papers)} papers into FAISS.",
            ),
        )
        deps.emit_event(run_id, {"stage": "paper_processing", "progress": 36, "message": "Processing paper PDFs..."})

        processed_list: list[ProcessedPaper] = []
        full_pdf_count = 0
        for idx, paper in enumerate(papers, start=1):
            processed = await deps.pdf_service.process_paper(paper)
            chunk_count = deps.vector_store.index_processed_paper(paper, processed)
            processed.chunk_count = chunk_count
            if processed.extraction_source == "full_pdf":
                full_pdf_count += 1
            deps.repository.save_processed_paper(run_id, processed)
            processed_list.append(processed)
            pct = 36 + int((idx / max(len(papers), 1)) * 12)
            deps.emit_event(
                run_id,
                {
                    "stage": "paper_processing",
                    "progress": pct,
                    "message": f"Processed {paper.citation_key} ({processed.extraction_source}, {processed.page_count} pages)",
                },
            )

        deps.repository.update_run_stage(
            run_id,
            current_stage="paper_processing",
            progress_pct=48,
            log_entry=StageLogEntry(
                stage="paper_processing",
                status="completed",
                message=f"Processed {len(processed_list)} papers ({full_pdf_count} full PDFs, {len(processed_list) - full_pdf_count} abstract-only fallbacks).",
            ),
        )
        return {"processed_papers": processed_list}

    return processor_node
