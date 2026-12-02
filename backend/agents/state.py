"""Shared LangGraph workflow state and runtime dependency container."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypedDict

from backend.database.repository import ResearchRepository
from backend.models.schemas import (
    ExperimentDesign,
    ExperimentExecutionResult,
    GapAnalysisReport,
    PaperAnalysis,
    PaperComparisonReport,
    PaperRecord,
    ProcessedPaper,
    ResearchPlan,
    ResearchReport,
)
from backend.services.academic_search import AcademicSearchService
from backend.services.gemini_client import GeminiService
from backend.services.pdf_processor import PDFProcessorService
from backend.services.vector_store import PaperVectorStore


class ResearchGraphState(TypedDict, total=False):
    run_id: str
    question: str
    domain: str
    max_papers: int
    run_experiment: bool
    search_attempts: int
    status: str
    plan: ResearchPlan
    papers: list[PaperRecord]
    processed_papers: list[ProcessedPaper]
    analyses: list[PaperAnalysis]
    comparison: PaperComparisonReport
    gaps: GapAnalysisReport
    experiment_design: ExperimentDesign
    experiment_result: ExperimentExecutionResult
    report: ResearchReport
    error_message: str | None


@dataclass
class AgentDeps:
    repository: ResearchRepository
    gemini: GeminiService
    search_service: AcademicSearchService
    pdf_service: PDFProcessorService
    vector_store: PaperVectorStore
    experiments_dir: Path
    experiment_timeout_sec: int
    emit_event: Callable[[str, dict], None]
