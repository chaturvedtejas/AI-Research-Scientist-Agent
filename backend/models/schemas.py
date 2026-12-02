"""Pydantic data models shared across ResearchMind AI agents, APIs, and database."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ResearchDomain(str, Enum):
    MACHINE_LEARNING = "Machine Learning"
    NLP = "Natural Language Processing"
    COMPUTER_VISION = "Computer Vision"
    TABULAR_ML = "Tabular & Imbalanced Learning"
    GRAPH_ML = "Graph Neural Networks"
    REINFORCEMENT_LEARNING = "Reinforcement Learning"
    HEALTHCARE_AI = "Healthcare & Biomedical AI"
    SYSTEMS_ML = "Efficient & Systems ML"


class RunStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL_COMPLETED = "partial_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class CreateResearchRunRequest(BaseModel):
    question: str = Field(..., min_length=10, max_length=1500)
    domain: str = Field(default=ResearchDomain.MACHINE_LEARNING.value, max_length=120)
    max_papers: int = Field(default=6, ge=3, le=15)
    run_experiment: bool = Field(default=True)


class ResearchPlan(BaseModel):
    research_question: str
    domain: str
    sub_questions: list[str] = Field(default_factory=list, min_length=1, max_length=6)
    search_queries: list[str] = Field(default_factory=list, min_length=1, max_length=6)
    task_type: Literal["tabular_classification", "tabular_regression", "text_classification", "general_ml"] = "tabular_classification"
    target_metrics: list[str] = Field(default_factory=list)
    inclusion_notes: str = ""


class PaperRecord(BaseModel):
    paper_id: str
    citation_key: str = ""  # e.g., "P1"
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    published_date: str | None = None
    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    source_provider: Literal["openalex", "arxiv", "semantic_scholar"]
    source_url: str
    pdf_url: str | None = None
    abstract: str = ""
    citation_count: int = 0
    relevance_score: float = 0.0


class ExtractedSection(BaseModel):
    section_name: str
    content: str
    page_start: int | None = None
    page_end: int | None = None


class EquationItem(BaseModel):
    latex_or_raw: str
    meaning: str
    page_number: int | None = None


class ProcessedPaper(BaseModel):
    paper_id: str
    extraction_source: Literal["full_pdf", "abstract_only"]
    local_pdf_path: str | None = None
    page_count: int = 0
    sections: list[ExtractedSection] = Field(default_factory=list)
    equations_raw: list[EquationItem] = Field(default_factory=list)
    references_raw: list[str] = Field(default_factory=list)
    chunk_count: int = 0
    extraction_notes: str = ""


class PaperAnalysis(BaseModel):
    paper_id: str
    citation_key: str
    paper_title: str
    research_problem: str
    proposed_solution: str
    model_architecture: str
    datasets: list[str] = Field(default_factory=list)
    experimental_methodology: str
    evaluation_metrics: list[str] = Field(default_factory=list)
    reported_results: str
    equation_explanations: list[EquationItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    potential_improvements: list[str] = Field(default_factory=list)
    evidence_level: Literal["full_pdf", "abstract_only"] = "abstract_only"


class ComparisonRow(BaseModel):
    citation_key: str
    paper_id: str
    paper_title: str
    year: int | None = None
    research_objective: str
    models_used: str
    datasets: str
    methodology: str
    evaluation_metrics: str
    reported_results: str
    limitations: str


class MetricCompatibilityNote(BaseModel):
    metric_group: str
    comparable_papers: list[str] = Field(default_factory=list)
    incompatible_warning: str


class PaperComparisonReport(BaseModel):
    rows: list[ComparisonRow] = Field(default_factory=list)
    metric_compatibility_notes: list[MetricCompatibilityNote] = Field(default_factory=list)
    cross_paper_synthesis: str = ""


class ResearchGapItem(BaseModel):
    gap_id: str
    category: Literal[
        "common_limitation",
        "unexplored_approach",
        "conflicting_findings",
        "dataset_limitation",
        "computational_limitation",
    ]
    title: str
    evidence_observation: str
    ai_hypothesis: str
    supporting_citation_keys: list[str] = Field(default_factory=list)
    supporting_paper_ids: list[str] = Field(default_factory=list)
    local_testability_score: int = Field(default=3, ge=1, le=5)


class GapAnalysisReport(BaseModel):
    evidence_supported_gaps: list[ResearchGapItem] = Field(default_factory=list)
    research_opportunities: list[str] = Field(default_factory=list)
    selected_opportunity: str = ""
    unsupported_claims_flagged: list[str] = Field(default_factory=list)


class ExperimentTemplateId(str, Enum):
    TABULAR_CLASSIFICATION = "tabular_classification"
    TABULAR_REGRESSION = "tabular_regression"
    TEXT_CLASSIFICATION = "text_classification"


class ExperimentDesign(BaseModel):
    template_id: ExperimentTemplateId
    dataset_id: str
    dataset_source: str
    research_hypothesis: str
    baseline_model: str
    proposed_approach: str
    training_config: dict[str, Any] = Field(default_factory=dict)
    evaluation_metrics: list[str] = Field(default_factory=list)
    expected_challenges: list[str] = Field(default_factory=list)
    random_seed: int = 42


class ExperimentExecutionResult(BaseModel):
    status: Literal["completed", "failed", "skipped"]
    template_id: str
    dataset_name: str
    dataset_source: str
    dataset_shape: str = ""
    baseline_model: str
    proposed_model: str
    training_config: dict[str, Any] = Field(default_factory=dict)
    random_seed: int = 42
    training_time_sec: float = 0.0
    primary_metric_name: str = ""
    baseline_metrics: dict[str, float] = Field(default_factory=dict)
    proposed_metrics: dict[str, float] = Field(default_factory=dict)
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    verdict: Literal["supported", "refuted", "inconclusive", "failed", "not_run"] = "not_run"
    verdict_rationale: str = ""
    error_message: str | None = None


class BibliographyEntry(BaseModel):
    citation_key: str
    paper_id: str
    title: str
    authors: list[str]
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    source_url: str
    pdf_url: str | None = None


class ResearchReport(BaseModel):
    markdown_content: str
    bibliography: list[BibliographyEntry] = Field(default_factory=list)
    citation_audit_passed: bool = False
    unverified_citations: list[str] = Field(default_factory=list)


class StageLogEntry(BaseModel):
    stage: str
    status: Literal["started", "completed", "warning", "failed"]
    message: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ResearchSessionDetail(BaseModel):
    run_id: str
    question: str
    domain: str
    max_papers: int
    run_experiment: bool
    status: str
    current_stage: str
    progress_pct: int
    plan: ResearchPlan | None = None
    papers: list[PaperRecord] = Field(default_factory=list)
    processed_papers: list[ProcessedPaper] = Field(default_factory=list)
    analyses: list[PaperAnalysis] = Field(default_factory=list)
    comparison: PaperComparisonReport | None = None
    gaps: GapAnalysisReport | None = None
    experiment_design: ExperimentDesign | None = None
    experiment_result: ExperimentExecutionResult | None = None
    report: ResearchReport | None = None
    stage_logs: list[StageLogEntry] = Field(default_factory=list)
    error_message: str | None = None
    created_at: str
    completed_at: str | None = None
