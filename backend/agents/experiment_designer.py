"""Node 7: Experiment Design Agent."""

from __future__ import annotations

import json

from backend.agents.state import AgentDeps, ResearchGraphState
from backend.models.schemas import ExperimentDesign, ExperimentTemplateId, StageLogEntry

SYSTEM_PROMPT = """You are designing a small, reproducible machine learning experiment to test an identified research opportunity.
You MUST select one of the audited templates:
- tabular_classification (datasets: breast_cancer, wine, digits)
- tabular_regression (datasets: diabetes, california_housing)
- text_classification (datasets: 20newsgroups)

IMPORTANT RULES:
- Never claim experimental results before the experiment runs.
- Keep hyperparameters lightweight (epochs <= 50, cv_folds = 5, random_seed = 42) so it runs reliably on CPU or 4GB VRAM.
- Clearly specify baseline_model, proposed_approach, and expected_challenges."""


def make_experiment_designer_node(deps: AgentDeps):
    def experiment_designer_node(state: ResearchGraphState) -> dict:
        run_id = state["run_id"]
        gaps = state.get("gaps")
        plan = state.get("plan")

        deps.repository.update_run_stage(
            run_id,
            current_stage="experiment_design",
            progress_pct=85,
            log_entry=StageLogEntry(
                stage="experiment_design",
                status="started",
                message="Designing a controlled baseline-vs-proposed experiment proposal.",
            ),
        )
        deps.emit_event(run_id, {"stage": "experiment_design", "progress": 85, "message": "Designing ML experiment..."})

        prompt = (
            f"Research Question: {state['question']}\n"
            f"Suggested Task Type: {plan.task_type if plan else 'tabular_classification'}\n"
            f"Selected Research Opportunity: {gaps.selected_opportunity if gaps else state['question']}\n"
            f"Identified Gaps: {json.dumps([g.model_dump() for g in gaps.evidence_supported_gaps[:3]], indent=2) if gaps else '[]'}\n\n"
            "Produce a valid ExperimentDesign JSON using one of the allowed templates and datasets."
        )
        design = deps.gemini.generate_structured(prompt, ExperimentDesign, SYSTEM_PROMPT)

        # Enforce safe template bounds deterministically
        if design.template_id not in set(ExperimentTemplateId):
            design.template_id = ExperimentTemplateId.TABULAR_CLASSIFICATION
        design.training_config.setdefault("cv_folds", 5)
        design.training_config["epochs"] = min(int(design.training_config.get("epochs", 40)), 60)
        design.random_seed = int(design.random_seed or 42)

        deps.repository.save_experiment_design(run_id, design)
        deps.repository.update_run_stage(
            run_id,
            current_stage="experiment_design",
            progress_pct=88,
            log_entry=StageLogEntry(
                stage="experiment_design",
                status="completed",
                message=f"Designed {design.template_id.value} experiment on dataset '{design.dataset_id}' (seed={design.random_seed}).",
            ),
        )
        deps.emit_event(run_id, {"stage": "experiment_design", "progress": 88})
        return {"experiment_design": design}

    return experiment_designer_node
