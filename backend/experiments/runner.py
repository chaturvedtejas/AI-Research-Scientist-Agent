"""Controlled subprocess runner for audited ML experiment templates."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from backend.experiments.templates import TEMPLATE_REGISTRY
from backend.models.schemas import ExperimentDesign, ExperimentExecutionResult

logger = logging.getLogger(__name__)


def execute_experiment_isolated(
    design: ExperimentDesign,
    work_dir: Path,
    timeout_sec: int = 180,
) -> ExperimentExecutionResult:
    """Execute a validated ExperimentDesign in an isolated subprocess with strict timeout."""
    work_dir.mkdir(parents=True, exist_ok=True)
    spec_path = work_dir / "experiment_spec.json"
    result_path = work_dir / "experiment_result.json"
    spec_path.write_text(design.model_dump_json(indent=2), encoding="utf-8")

    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "backend.experiments.runner",
                "--spec",
                str(spec_path),
                "--out",
                str(result_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not result_path.exists():
            err = (proc.stderr or proc.stdout or "Experiment subprocess failed").strip()[:600]
            logger.error("Controlled experiment failed: %s", err)
            return ExperimentExecutionResult(
                status="failed",
                template_id=design.template_id.value,
                dataset_name=design.dataset_id,
                dataset_source=design.dataset_source,
                baseline_model=design.baseline_model,
                proposed_model=design.proposed_approach,
                training_config=design.training_config,
                random_seed=design.random_seed,
                verdict="failed",
                verdict_rationale="Experiment execution failed before producing metrics.",
                error_message=err,
            )
        return ExperimentExecutionResult.model_validate_json(result_path.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        return ExperimentExecutionResult(
            status="failed",
            template_id=design.template_id.value,
            dataset_name=design.dataset_id,
            dataset_source=design.dataset_source,
            baseline_model=design.baseline_model,
            proposed_model=design.proposed_approach,
            training_config=design.training_config,
            random_seed=design.random_seed,
            verdict="failed",
            verdict_rationale=f"Experiment terminated after exceeding {timeout_sec}s timeout.",
            error_message=f"Timeout after {timeout_sec}s",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="ResearchMind AI Controlled Experiment Runner")
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    design = ExperimentDesign.model_validate_json(args.spec.read_text(encoding="utf-8"))
    runner_fn = TEMPLATE_REGISTRY.get(design.template_id.value)
    if runner_fn is None:
        raise ValueError(f"Unsupported experiment template: {design.template_id.value}")
    result = runner_fn(design)
    args.out.write_text(result.model_dump_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
