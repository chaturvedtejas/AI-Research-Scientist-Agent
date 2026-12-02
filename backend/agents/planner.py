"""Node 1: Research Planner Agent."""

from __future__ import annotations

import logging

from backend.agents.state import AgentDeps, ResearchGraphState
from backend.models.schemas import ResearchPlan, StageLogEntry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior machine learning research scientist planning a literature review and validation experiment.
Given a research question and domain, decompose it into 3-4 focused sub-questions, generate 3 concise keyword search queries suitable for OpenAlex/arXiv, identify the closest ML task_type (tabular_classification, tabular_regression, text_classification, or general_ml), and list target evaluation metrics."""


def make_planner_node(deps: AgentDeps):
    def planner_node(state: ResearchGraphState) -> dict:
        run_id = state["run_id"]
        question = state["question"]
        domain = state["domain"]

        deps.repository.update_run_stage(
            run_id,
            status="running",
            current_stage="planning",
            progress_pct=8,
            log_entry=StageLogEntry(
                stage="planning",
                status="started",
                message="Decomposing research question into sub-questions and academic search queries.",
            ),
        )
        deps.emit_event(run_id, {"stage": "planning", "progress": 8, "message": "Planning research strategy..."})

        prompt = (
            f"Research Question: {question}\n"
            f"Research Domain: {domain}\n\n"
            "Generate a structured ResearchPlan with concise academic search queries (3-6 keywords per query)."
        )
        plan = deps.gemini.generate_structured(prompt, ResearchPlan, SYSTEM_PROMPT)
        plan.research_question = question
        plan.domain = domain

        deps.repository.save_plan(run_id, plan)
        deps.repository.update_run_stage(
            run_id,
            current_stage="planning",
            progress_pct=15,
            log_entry=StageLogEntry(
                stage="planning",
                status="completed",
                message=f"Generated {len(plan.sub_questions)} sub-questions and {len(plan.search_queries)} search queries.",
            ),
        )
        deps.emit_event(run_id, {"stage": "planning", "progress": 15, "plan": plan.model_dump()})
        return {"plan": plan, "search_attempts": 0}

    return planner_node
