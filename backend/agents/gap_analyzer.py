"""Node 6: Research Gap Analysis Agent."""

from __future__ import annotations

import json

from backend.agents.state import AgentDeps, ResearchGraphState
from backend.models.schemas import GapAnalysisReport, StageLogEntry

SYSTEM_PROMPT = """You are an ML research scientist identifying evidence-grounded research gaps.
STRICT SEPARATION RULE:
1. `evidence_observation` must describe ONLY concrete facts directly observed in the cited papers (with exact citation keys like P1, P2).
2. `ai_hypothesis` must clearly state your proposed scientific hypothesis or unexplored opportunity derived from that evidence.
3. Every gap MUST cite at least one valid citation key from the provided list.
4. Score `local_testability_score` (1-5) based on whether the hypothesis can be tested cleanly on a small public dataset using scikit-learn or lightweight PyTorch."""


def make_gap_analyzer_node(deps: AgentDeps):
    def gap_analyzer_node(state: ResearchGraphState) -> dict:
        run_id = state["run_id"]
        analyses = state.get("analyses", [])
        comparison = state.get("comparison")
        papers = state.get("papers", [])

        deps.repository.update_run_stage(
            run_id,
            current_stage="gap_analysis",
            progress_pct=77,
            log_entry=StageLogEntry(
                stage="gap_analysis",
                status="started",
                message="Clustering limitations, conflicting findings, and dataset/compute gaps across literature.",
            ),
        )
        deps.emit_event(run_id, {"stage": "gap_analysis", "progress": 77, "message": "Identifying research gaps..."})

        # Retrieve top limitations/future-work chunks from FAISS for deeper grounding
        paper_ids = [p.paper_id for p in papers]
        rag_chunks = deps.vector_store.search(
            f"limitations challenges future work dataset bias compute {state['question']}",
            paper_ids=paper_ids,
            top_k=8,
        )
        citation_by_pid = {p.paper_id: p.citation_key for p in papers}
        rag_context = [
            {
                "citation_key": citation_by_pid.get(c["paper_id"], ""),
                "section": c["section_name"],
                "page": c["page_number"],
                "excerpt": c["content"][:500],
            }
            for c in rag_chunks
        ]

        prompt = (
            f"Research Question: {state['question']}\n\n"
            f"Comparison Synthesis: {comparison.cross_paper_synthesis if comparison else ''}\n\n"
            f"Paper Limitations & Details:\n"
            + json.dumps(
                [
                    {
                        "citation_key": a.citation_key,
                        "paper_id": a.paper_id,
                        "datasets": a.datasets,
                        "limitations": a.limitations,
                        "improvements": a.potential_improvements,
                    }
                    for a in analyses
                ],
                indent=2,
            )
            + f"\n\nFAISS Retrieved Grounding Excerpts:\n{json.dumps(rag_context, indent=2)}\n\n"
            "Generate a GapAnalysisReport separating evidence_observation from ai_hypothesis."
        )
        gaps = deps.gemini.generate_structured(prompt, GapAnalysisReport, SYSTEM_PROMPT)

        # Deterministic citation validation on gaps
        pid_by_citation = {p.citation_key: p.paper_id for p in papers}
        validated_gaps = []
        for g in gaps.evidence_supported_gaps:
            valid_keys = [k for k in g.supporting_citation_keys if k in pid_by_citation]
            if not valid_keys:
                gaps.unsupported_claims_flagged.append(f"Dropped ungrounded gap '{g.title}' (no valid paper citation).")
                continue
            g.supporting_citation_keys = valid_keys
            g.supporting_paper_ids = [pid_by_citation[k] for k in valid_keys]
            validated_gaps.append(g)

        gaps.evidence_supported_gaps = validated_gaps
        deps.repository.save_gaps(run_id, gaps)
        deps.repository.update_run_stage(
            run_id,
            current_stage="gap_analysis",
            progress_pct=82,
            log_entry=StageLogEntry(
                stage="gap_analysis",
                status="completed",
                message=f"Identified {len(gaps.evidence_supported_gaps)} evidence-backed gaps.",
            ),
        )
        deps.emit_event(run_id, {"stage": "gap_analysis", "progress": 82})
        return {"gaps": gaps}

    return gap_analyzer_node
