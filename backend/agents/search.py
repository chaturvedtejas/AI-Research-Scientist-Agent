"""Node 2: Paper Search Agent."""

from __future__ import annotations

import logging

from backend.agents.state import AgentDeps, ResearchGraphState
from backend.models.schemas import StageLogEntry

logger = logging.getLogger(__name__)


def make_search_node(deps: AgentDeps):
    async def search_node(state: ResearchGraphState) -> dict:
        run_id = state["run_id"]
        plan = state["plan"]
        max_papers = state["max_papers"]
        attempts = state.get("search_attempts", 0) + 1

        queries = list(plan.search_queries)
        if attempts > 1:
            # Broaden queries using raw question keywords on retry
            queries = [state["question"], state["domain"]] + queries[:1]

        deps.repository.update_run_stage(
            run_id,
            current_stage="paper_search",
            progress_pct=22,
            log_entry=StageLogEntry(
                stage="paper_search",
                status="started",
                message=f"Searching OpenAlex, arXiv, and Semantic Scholar (attempt {attempts})...",
            ),
        )
        deps.emit_event(run_id, {"stage": "paper_search", "progress": 22, "message": "Querying academic APIs..."})

        papers = await deps.search_service.discover_papers(queries, max_papers=max_papers)
        if not papers:
            msg = "No academic papers matched the search queries across OpenAlex, arXiv, or Semantic Scholar."
            deps.repository.update_run_stage(
                run_id,
                current_stage="paper_search",
                progress_pct=25,
                log_entry=StageLogEntry(stage="paper_search", status="warning", message=msg),
            )
            return {"papers": [], "search_attempts": attempts}

        deps.repository.save_papers(run_id, papers)
        deps.repository.update_run_stage(
            run_id,
            current_stage="paper_search",
            progress_pct=30,
            log_entry=StageLogEntry(
                stage="paper_search",
                status="completed",
                message=f"Retrieved and deduplicated {len(papers)} real academic papers.",
            ),
        )
        deps.emit_event(
            run_id,
            {"stage": "paper_search", "progress": 30, "paper_count": len(papers)},
        )
        return {"papers": papers, "search_attempts": attempts}

    return search_node
