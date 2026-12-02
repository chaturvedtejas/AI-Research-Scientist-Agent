"""Node 8: Experiment Execution Module (Controlled Template Runner)."""

from __future__ import annotations

from backend.agents.state import AgentDeps, ResearchGraphState
from backend.experiments.runner import execute_experiment_isolated
from backend.models.schemas import StageLogEntry


def make_experiment_executor_node(deps: AgentDeps):
    def experiment_executor_node(state: ResearchGraphState) -> dict:
        run_id = state["run_id"]
        design = state["experiment_design"]

        deps.repository.update_run_stage(
            run_id,
            current_stage="experiment_execution",
            progress_pct=90,
            log_entry=StageLogEntry(
                stage="experiment_execution",
                status="started",
                message=f"Executing controlled {design.template_id.value} experiment in isolated subprocess...",
            ),
        )
        deps.emit_event(run_id, {"stage": "experiment_execution", "progress": 90, "message": "Running ML experiment..."})

        work_dir = deps.experiments_dir / run_id
        result = execute_experiment_isolated(
            design=design,
            work_dir=work_dir,
            timeout_sec=deps.experiment_timeout_sec,
        )
        deps.repository.save_experiment_result(run_id, result)

        deps.repository.update_run_stage(
            run_id,
            current_stage="experiment_execution",
            progress_pct=94,
            log_entry=StageLogEntry(
                stage="experiment_execution",
                status="completed" if result.status == "completed" else "warning",
                message=f"Experiment finished with status='{result.status}', verdict='{result.verdict}' in {result.training_time_sec}s.",
            ),
        )
        deps.emit_event(
            run_id,
            {
                "stage": "experiment_execution",
                "progress": 94,
                "verdict": result.verdict,
                "baseline_metrics": result.baseline_metrics,
                "proposed_metrics": result.proposed_metrics,
            },
        )
        return {"experiment_result": result}

    return experiment_executor_node
