"""Node 9: Report Generation Agent with Deterministic Citation Auditing."""

from __future__ import annotations

import json

from backend.agents.state import AgentDeps, ResearchGraphState
from backend.models.schemas import ResearchReport, StageLogEntry
from backend.services.report_exporter import audit_citations, build_bibliography

SYSTEM_PROMPT = """You are a senior machine learning researcher writing a rigorous, publication-style Markdown research report.
Include ALL 10 numbered sections:
1. Research Question
2. Executive Summary
3. Literature Review
4. Paper Comparison
5. Research Gaps
6. Proposed Methodology
7. Experimental Results (if executed; otherwise state explicitly that experiments were not executed)
8. Discussion
9. Limitations
10. References

STRICT GROUNDING RULES:
- Cite papers inline strictly using their exact citation keys `[P1]`, `[P2]`, etc. Never invent `[P99]` or external uncited papers.
- Explicitly separate Published Literature Results (Section 3-4) from Locally Executed Experimental Results (Section 7).
- If the experimental verdict is `refuted` or `inconclusive`, report that honestly and NEVER claim an improvement."""


def make_reporter_node(deps: AgentDeps):
    def reporter_node(state: ResearchGraphState) -> dict:
        run_id = state["run_id"]
        papers = state.get("papers", [])
        analyses = state.get("analyses", [])
        comparison = state.get("comparison")
        gaps = state.get("gaps")
        design = state.get("experiment_design")
        exp_result = state.get("experiment_result")

        deps.repository.update_run_stage(
            run_id,
            current_stage="report_generation",
            progress_pct=96,
            log_entry=StageLogEntry(
                stage="report_generation",
                status="started",
                message="Synthesizing 10-section Markdown report and auditing inline citations.",
            ),
        )
        deps.emit_event(run_id, {"stage": "report_generation", "progress": 96, "message": "Generating research report..."})

        bibliography = build_bibliography(papers)
        bib_payload = [b.model_dump() for b in bibliography]

        prompt = (
            f"Research Question: {state['question']}\n"
            f"Domain: {state['domain']}\n\n"
            f"Verified Bibliography (ONLY cite these keys):\n{json.dumps(bib_payload, indent=2)}\n\n"
            f"Paper Analyses:\n{json.dumps([a.model_dump() for a in analyses], indent=2)}\n\n"
            f"Comparison Matrix:\n{comparison.model_dump_json(indent=2) if comparison else 'None'}\n\n"
            f"Gap Analysis:\n{gaps.model_dump_json(indent=2) if gaps else 'None'}\n\n"
            f"Experiment Design:\n{design.model_dump_json(indent=2) if design else 'None'}\n\n"
            f"Actual Executed Experiment Result:\n{exp_result.model_dump_json(indent=2) if exp_result else 'Experiment skipped by user.'}\n\n"
            "Write the complete 10-section Markdown research report now."
        )

        markdown = deps.gemini.generate_text(prompt, SYSTEM_PROMPT)
        audit_ok, unverified = audit_citations(markdown, papers)
        if not audit_ok:
            markdown += (
                "\n\n---\n> **Citation Audit Notice:** The following citation markers could not be verified "
                f"against retrieved papers and were flagged: {', '.join(unverified)}\n"
            )

        report = ResearchReport(
            markdown_content=markdown,
            bibliography=bibliography,
            citation_audit_passed=audit_ok,
            unverified_citations=unverified,
        )
        deps.repository.save_report(run_id, report)
        deps.repository.update_run_stage(
            run_id,
            status="completed",
            current_stage="completed",
            progress_pct=100,
            completed=True,
            log_entry=StageLogEntry(
                stage="report_generation",
                status="completed",
                message=f"Report finalized (citation_audit_passed={audit_ok}).",
            ),
        )
        deps.emit_event(
            run_id,
            {"stage": "completed", "progress": 100, "citation_audit_passed": audit_ok},
        )
        return {"report": report, "status": "completed"}

    return reporter_node
