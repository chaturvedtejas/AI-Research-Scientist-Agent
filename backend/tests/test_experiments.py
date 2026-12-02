"""Unit tests for controlled ML experiment execution and reproducibility."""

from pathlib import Path

from backend.experiments.runner import execute_experiment_isolated
from backend.models.schemas import ExperimentDesign, ExperimentTemplateId


def test_controlled_tabular_classification_is_reproducible(tmp_path: Path):
    design = ExperimentDesign(
        template_id=ExperimentTemplateId.TABULAR_CLASSIFICATION,
        dataset_id="breast_cancer",
        dataset_source="sklearn.datasets.load_breast_cancer",
        research_hypothesis="Random Forest with balanced class weights improves macro-F1 over Logistic Regression.",
        baseline_model="LogisticRegression",
        proposed_approach="Balanced RandomForest",
        training_config={"cv_folds": 3},
        evaluation_metrics=["accuracy", "macro_f1"],
        expected_challenges=["Small sample variance"],
        random_seed=42,
    )
    res1 = execute_experiment_isolated(design, tmp_path / "run1", timeout_sec=60)
    res2 = execute_experiment_isolated(design, tmp_path / "run2", timeout_sec=60)

    assert res1.status == "completed"
    assert res1.baseline_metrics["macro_f1"] == res2.baseline_metrics["macro_f1"]
    assert res1.proposed_metrics["macro_f1"] == res2.proposed_metrics["macro_f1"]
    assert res1.random_seed == 42
    assert res1.verdict in {"supported", "refuted", "inconclusive"}
