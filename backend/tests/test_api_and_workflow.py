"""Integration tests for FastAPI endpoints, SQLite repository, and citation auditing."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database.repository import ResearchRepository
from backend.main import create_app
from backend.models.schemas import PaperRecord, ResearchReport
from backend.services.report_exporter import audit_citations, export_markdown_to_pdf_bytes


def test_citation_auditor_flags_unverified_keys():
    papers = [
        PaperRecord(
            paper_id="p1",
            citation_key="P1",
            title="Verified Paper",
            authors=["Author A"],
            year=2024,
            source_provider="arxiv",
            source_url="https://arxiv.org/abs/2401.00001",
        )
    ]
    ok, bad = audit_citations("Claim supported by [P1].", papers)
    assert ok is True
    assert bad == []

    ok2, bad2 = audit_citations("Claim [P1] and fabricated [P9].", papers)
    assert ok2 is False
    assert bad2 == ["P9"]


def test_pdf_export_generates_valid_pdf_bytes():
    pdf_bytes = export_markdown_to_pdf_bytes("# 1. Research Question\n\nTesting PDF export [P1].", title="Test Report")
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500


def test_fastapi_health_and_run_endpoints(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    app = create_app()
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    repo = ResearchRepository(tmp_path / "test.db")
    repo.create_run("run_test1", "Compare focal loss vs SMOTE?", "Machine Learning", 5, True)
    repo.save_report(
        "run_test1",
        ResearchReport(
            markdown_content="# 1. Research Question\nCompare focal loss vs SMOTE.",
            bibliography=[],
            citation_audit_passed=True,
        ),
    )

    runs = client.get("/api/runs")
    assert runs.status_code == 200
    assert len(runs.json()["runs"]) == 1

    detail = client.get("/api/runs/run_test1")
    assert detail.status_code == 200
    assert detail.json()["question"] == "Compare focal loss vs SMOTE?"

    md_resp = client.get("/api/runs/run_test1/report/export?format=markdown")
    assert md_resp.status_code == 200
    assert "Research Question" in md_resp.text

    pdf_resp = client.get("/api/runs/run_test1/report/export?format=pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF")
