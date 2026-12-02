"""Unit tests for academic search deduplication, abstract reconstruction, and ranking."""

from backend.models.schemas import PaperRecord
from backend.services.academic_search import (
    AcademicSearchService,
    make_paper_id,
    reconstruct_openalex_abstract,
    score_relevance,
)


def test_reconstruct_openalex_abstract():
    inverted = {"Focal": [0], "loss": [1], "improves": [2], "imbalanced": [3], "classification": [4]}
    assert reconstruct_openalex_abstract(inverted) == "Focal loss improves imbalanced classification"


def test_deduplicate_merges_pdf_and_citations():
    p1 = PaperRecord(
        paper_id=make_paper_id("10.1000/abc", None, "Focal Loss for Dense Object Detection"),
        title="Focal Loss for Dense Object Detection",
        authors=["T. Lin"],
        year=2017,
        doi="10.1000/abc",
        source_provider="openalex",
        source_url="https://openalex.org/W1",
        pdf_url=None,
        abstract="Short",
        citation_count=1200,
    )
    p2 = PaperRecord(
        paper_id=make_paper_id("10.1000/abc", "1708.02002", "Focal Loss for Dense Object Detection"),
        title="Focal Loss for Dense Object Detection",
        authors=["T. Lin"],
        year=2017,
        doi="10.1000/abc",
        arxiv_id="1708.02002",
        source_provider="arxiv",
        source_url="https://arxiv.org/abs/1708.02002",
        pdf_url="https://arxiv.org/pdf/1708.02002.pdf",
        abstract="Longer verified abstract describing focal loss.",
        citation_count=0,
    )
    merged = AcademicSearchService.deduplicate_papers([p1, p2])
    assert len(merged) == 1
    assert merged[0].pdf_url == "https://arxiv.org/pdf/1708.02002.pdf"
    assert merged[0].citation_count == 1200
    assert "Longer verified abstract" in merged[0].abstract


def test_relevance_scoring_bounds():
    paper = PaperRecord(
        paper_id="p1",
        title="Class-Weighted Focal Loss for Imbalanced Tabular Learning",
        authors=["A. Researcher"],
        year=2023,
        source_provider="arxiv",
        source_url="https://arxiv.org/abs/2301.00001",
        pdf_url="https://arxiv.org/pdf/2301.00001.pdf",
        abstract="We evaluate focal loss and SMOTE on imbalanced tabular datasets.",
        citation_count=45,
    )
    score = score_relevance(paper, ["focal loss imbalanced tabular"])
    assert 0.4 <= score <= 1.0
