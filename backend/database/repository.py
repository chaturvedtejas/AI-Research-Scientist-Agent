"""Repository layer for persisting and loading research sessions, papers, chunks, and reports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.database.db import get_connection, init_db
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
    ResearchSessionDetail,
    StageLogEntry,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResearchRepository:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        init_db(db_path)

    def create_run(self, run_id: str, question: str, domain: str, max_papers: int, run_experiment: bool) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO research_runs (
                    run_id, question, domain, max_papers, run_experiment,
                    status, current_stage, progress_pct, stage_logs_json, created_at
                ) VALUES (?, ?, ?, ?, ?, 'queued', 'initialized', 0, '[]', ?)
                """,
                (run_id, question, domain, max_papers, int(run_experiment), _utc_now_iso()),
            )

    def update_run_stage(
        self,
        run_id: str,
        *,
        status: str | None = None,
        current_stage: str | None = None,
        progress_pct: int | None = None,
        error_message: str | None = None,
        completed: bool = False,
        log_entry: StageLogEntry | None = None,
    ) -> None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT stage_logs_json FROM research_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return
            logs = json.loads(row["stage_logs_json"] or "[]")
            if log_entry is not None:
                logs.append(log_entry.model_dump(mode="json"))

            updates: list[str] = ["stage_logs_json = ?"]
            params: list[Any] = [json.dumps(logs)]
            if status is not None:
                updates.append("status = ?")
                params.append(status)
            if current_stage is not None:
                updates.append("current_stage = ?")
                params.append(current_stage)
            if progress_pct is not None:
                updates.append("progress_pct = ?")
                params.append(progress_pct)
            if error_message is not None:
                updates.append("error_message = ?")
                params.append(error_message)
            if completed:
                updates.append("completed_at = ?")
                params.append(_utc_now_iso())

            params.append(run_id)
            conn.execute(f"UPDATE research_runs SET {', '.join(updates)} WHERE run_id = ?", tuple(params))

    def save_plan(self, run_id: str, plan: ResearchPlan) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE research_runs SET plan_json = ? WHERE run_id = ?",
                (plan.model_dump_json(), run_id),
            )

    def save_papers(self, run_id: str, papers: list[PaperRecord]) -> None:
        now = _utc_now_iso()
        with get_connection(self.db_path) as conn:
            for paper in papers:
                conn.execute(
                    """
                    INSERT INTO papers (
                        paper_id, title, authors_json, year, published_date, venue,
                        doi, arxiv_id, source_provider, source_url, pdf_url,
                        abstract, citation_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(paper_id) DO UPDATE SET
                        pdf_url = COALESCE(excluded.pdf_url, papers.pdf_url),
                        citation_count = MAX(excluded.citation_count, papers.citation_count),
                        abstract = CASE WHEN length(excluded.abstract) > length(papers.abstract) THEN excluded.abstract ELSE papers.abstract END
                    """,
                    (
                        paper.paper_id,
                        paper.title,
                        json.dumps(paper.authors),
                        paper.year,
                        paper.published_date,
                        paper.venue,
                        paper.doi,
                        paper.arxiv_id,
                        paper.source_provider,
                        paper.source_url,
                        paper.pdf_url,
                        paper.abstract,
                        paper.citation_count,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO run_papers (run_id, paper_id, citation_key, relevance_score)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(run_id, paper_id) DO UPDATE SET
                        citation_key = excluded.citation_key,
                        relevance_score = excluded.relevance_score
                    """,
                    (run_id, paper.paper_id, paper.citation_key, paper.relevance_score),
                )

    def save_processed_paper(self, run_id: str, processed: ProcessedPaper) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE run_papers SET processed_json = ? WHERE run_id = ? AND paper_id = ?",
                (processed.model_dump_json(), run_id, processed.paper_id),
            )

    def save_paper_analysis(self, run_id: str, analysis: PaperAnalysis) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE run_papers SET analysis_json = ? WHERE run_id = ? AND paper_id = ?",
                (analysis.model_dump_json(), run_id, analysis.paper_id),
            )

    def save_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return
        with get_connection(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO paper_chunks (
                    chunk_id, paper_id, faiss_id, section_name, page_number, content
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["chunk_id"],
                        c["paper_id"],
                        c["faiss_id"],
                        c["section_name"],
                        c.get("page_number"),
                        c["content"],
                    )
                    for c in chunks
                ],
            )

    def get_chunks_by_faiss_ids(self, faiss_ids: list[int], paper_ids: list[str] | None = None) -> list[dict[str, Any]]:
        if not faiss_ids:
            return []
        placeholders = ",".join("?" for _ in faiss_ids)
        query = f"SELECT * FROM paper_chunks WHERE faiss_id IN ({placeholders})"
        params: list[Any] = list(faiss_ids)
        if paper_ids:
            p_placeholders = ",".join("?" for _ in paper_ids)
            query += f" AND paper_id IN ({p_placeholders})"
            params.extend(paper_ids)
        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            return [dict(r) for r in rows]

    def save_comparison(self, run_id: str, comparison: PaperComparisonReport) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE research_runs SET comparison_json = ? WHERE run_id = ?",
                (comparison.model_dump_json(), run_id),
            )

    def save_gaps(self, run_id: str, gaps: GapAnalysisReport) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE research_runs SET gaps_json = ? WHERE run_id = ?",
                (gaps.model_dump_json(), run_id),
            )

    def save_experiment_design(self, run_id: str, design: ExperimentDesign) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE research_runs SET experiment_design_json = ? WHERE run_id = ?",
                (design.model_dump_json(), run_id),
            )

    def save_experiment_result(self, run_id: str, result: ExperimentExecutionResult) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE research_runs SET experiment_result_json = ? WHERE run_id = ?",
                (result.model_dump_json(), run_id),
            )

    def save_report(self, run_id: str, report: ResearchReport) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE research_runs SET report_json = ? WHERE run_id = ?",
                (report.model_dump_json(), run_id),
            )

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT run_id, question, domain, max_papers, run_experiment,
                       status, current_stage, progress_pct, created_at, completed_at
                FROM research_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> ResearchSessionDetail | None:
        with get_connection(self.db_path) as conn:
            run_row = conn.execute("SELECT * FROM research_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not run_row:
                return None

            paper_rows = conn.execute(
                """
                SELECT p.*, rp.citation_key, rp.relevance_score, rp.processed_json, rp.analysis_json
                FROM run_papers rp
                JOIN papers p ON p.paper_id = rp.paper_id
                WHERE rp.run_id = ?
                ORDER BY rp.id ASC
                """,
                (run_id,),
            ).fetchall()

        papers: list[PaperRecord] = []
        processed: list[ProcessedPaper] = []
        analyses: list[PaperAnalysis] = []

        for r in paper_rows:
            papers.append(
                PaperRecord(
                    paper_id=r["paper_id"],
                    citation_key=r["citation_key"],
                    title=r["title"],
                    authors=json.loads(r["authors_json"] or "[]"),
                    year=r["year"],
                    published_date=r["published_date"],
                    venue=r["venue"],
                    doi=r["doi"],
                    arxiv_id=r["arxiv_id"],
                    source_provider=r["source_provider"],
                    source_url=r["source_url"],
                    pdf_url=r["pdf_url"],
                    abstract=r["abstract"],
                    citation_count=r["citation_count"],
                    relevance_score=r["relevance_score"],
                )
            )
            if r["processed_json"]:
                processed.append(ProcessedPaper.model_validate_json(r["processed_json"]))
            if r["analysis_json"]:
                analyses.append(PaperAnalysis.model_validate_json(r["analysis_json"]))

        return ResearchSessionDetail(
            run_id=run_row["run_id"],
            question=run_row["question"],
            domain=run_row["domain"],
            max_papers=run_row["max_papers"],
            run_experiment=bool(run_row["run_experiment"]),
            status=run_row["status"],
            current_stage=run_row["current_stage"],
            progress_pct=run_row["progress_pct"],
            plan=ResearchPlan.model_validate_json(run_row["plan_json"]) if run_row["plan_json"] else None,
            papers=papers,
            processed_papers=processed,
            analyses=analyses,
            comparison=PaperComparisonReport.model_validate_json(run_row["comparison_json"])
            if run_row["comparison_json"]
            else None,
            gaps=GapAnalysisReport.model_validate_json(run_row["gaps_json"]) if run_row["gaps_json"] else None,
            experiment_design=ExperimentDesign.model_validate_json(run_row["experiment_design_json"])
            if run_row["experiment_design_json"]
            else None,
            experiment_result=ExperimentExecutionResult.model_validate_json(run_row["experiment_result_json"])
            if run_row["experiment_result_json"]
            else None,
            report=ResearchReport.model_validate_json(run_row["report_json"]) if run_row["report_json"] else None,
            stage_logs=[StageLogEntry.model_validate(item) for item in json.loads(run_row["stage_logs_json"] or "[]")],
            error_message=run_row["error_message"],
            created_at=run_row["created_at"],
            completed_at=run_row["completed_at"],
        )

    def delete_run(self, run_id: str) -> bool:
        with get_connection(self.db_path) as conn:
            cur = conn.execute("DELETE FROM research_runs WHERE run_id = ?", (run_id,))
            return cur.rowcount > 0
