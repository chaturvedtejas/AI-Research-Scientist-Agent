"""Node 5: Paper Comparison Agent."""

from __future__ import annotations

import json

from backend.agents.state import AgentDeps, ResearchGraphState
from backend.models.schemas import PaperComparisonReport, StageLogEntry

SYSTEM_PROMPT = """You are comparing multiple machine learning research papers objectively.
Build a structured comparison table across research objectives, models, datasets, methodologies, evaluation metrics, reported results, and limitations.
CRITICAL RULE: Do not treat incompatible metrics (e.g., Accuracy vs. Macro-F1 vs. RMSE, or different datasets) as directly equivalent. Explicitly document incompatible metric comparisons in metric_compatibility_notes."""


def make_comparator_node(deps: AgentDeps):
    def comparator_node(state: ResearchGraphState) -> dict:
        run_id = state["run_id"]
        analyses = state.get("analyses", [])
        paper_years = {p.paper_id: p.year for p in state.get("papers", [])}

        deps.repository.update_run_stage(
            run_id,
            current_stage="paper_comparison",
            progress_pct=68,
            log_entry=StageLogEntry(
                stage="paper_comparison",
                status="started",
                message="Comparing models, datasets, methodologies, and metric compatibility across papers.",
            ),
        )
        deps.emit_event(run_id, {"stage": "paper_comparison", "progress": 68, "message": "Building cross-paper comparison..."})

        compact = [
            {
                "citation_key": a.citation_key,
                "paper_id": a.paper_id,
                "title": a.paper_title,
                "year": paper_years.get(a.paper_id),
                "problem": a.research_problem,
                "solution": a.proposed_solution,
                "architecture": a.model_architecture,
                "datasets": a.datasets,
                "methodology": a.experimental_methodology,
                "metrics": a.evaluation_metrics,
                "reported_results": a.reported_results,
                "limitations": a.limitations,
            }
            for a in analyses
        ]
        prompt = (
            f"Research Question: {state['question']}\n\n"
            f"Analyzed Papers:\n{json.dumps(compact, indent=2)}\n\n"
            "Produce a PaperComparisonReport preserving exact citation_key and paper_id values."
        )
        comparison = deps.gemini.generate_structured(prompt, PaperComparisonReport, SYSTEM_PROMPT)

        valid_ids = {a.paper_id: a.citation_key for a in analyses}
        for row in comparison.rows:
            if row.paper_id not in valid_ids:
                # Re-link by citation_key if model swapped ID formatting
                match = next((a for a in analyses if a.citation_key == row.citation_key), None)
                if match:
                    row.paper_id = match.paper_id

        deps.repository.save_comparison(run_id, comparison)
        deps.repository.update_run_stage(
            run_id,
            current_stage="paper_comparison",
            progress_pct=73,
            log_entry=StageLogEntry(
                stage="paper_comparison",
                status="completed",
                message=f"Constructed comparison matrix for {len(comparison.rows)} papers with {len(comparison.metric_compatibility_notes)} metric compatibility notes.",
            ),
        )
        deps.emit_event(run_id, {"stage": "paper_comparison", "progress": 73})
        return {"comparison": comparison}

    return comparator_node
