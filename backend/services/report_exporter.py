"""Report formatting, citation auditing, and Markdown/PDF export service."""

from __future__ import annotations

import io
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from backend.models.schemas import BibliographyEntry, PaperRecord

CITATION_TAG_RE = re.compile(r"\[(P\d+)\]")


def audit_citations(markdown_text: str, papers: list[PaperRecord]) -> tuple[bool, list[str]]:
    """Verify every [Px] citation in the generated report exists in retrieved papers."""
    valid_keys = {p.citation_key for p in papers if p.citation_key}
    referenced = sorted(set(CITATION_TAG_RE.findall(markdown_text)))
    unverified = [key for key in referenced if key not in valid_keys]
    return len(unverified) == 0, unverified


def build_bibliography(papers: list[PaperRecord]) -> list[BibliographyEntry]:
    entries: list[BibliographyEntry] = []
    for p in papers:
        entries.append(
            BibliographyEntry(
                citation_key=p.citation_key,
                paper_id=p.paper_id,
                title=p.title,
                authors=p.authors,
                year=p.year,
                venue=p.venue,
                doi=p.doi,
                source_url=p.source_url,
                pdf_url=p.pdf_url,
            )
        )
    return entries


def export_markdown_to_pdf_bytes(markdown_content: str, title: str = "ResearchMind AI Report") -> bytes:
    """Render structured Markdown report content into a clean PDF document using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
        title=title,
    )
    styles = getSampleStyleSheet()
    h1_style = ParagraphStyle(
        "RMH1",
        parent=styles["Heading1"],
        fontSize=16,
        leading=20,
        spaceBefore=14,
        spaceAfter=8,
        textColor=colors.HexColor("#0F172A"),
    )
    h2_style = ParagraphStyle(
        "RMH2",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#1E293B"),
    )
    h3_style = ParagraphStyle(
        "RMH3",
        parent=styles["Heading3"],
        fontSize=11,
        leading=15,
        spaceBefore=8,
        spaceAfter=4,
        textColor=colors.HexColor("#334155"),
    )
    body_style = ParagraphStyle(
        "RMBody",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14.5,
        spaceAfter=6,
        textColor=colors.HexColor("#1E293B"),
    )
    bullet_style = ParagraphStyle(
        "RMBullet",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
    )

    story = []
    for raw_line in markdown_content.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 4))
            continue
        safe = escape(line)
        safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
        if line.startswith("# "):
            story.append(Paragraph(safe[2:].strip(), h1_style))
        elif line.startswith("## "):
            story.append(Paragraph(safe[3:].strip(), h2_style))
        elif line.startswith("### "):
            story.append(Paragraph(safe[4:].strip(), h3_style))
        elif line.startswith("- ") or line.startswith("* "):
            story.append(Paragraph(f"&bull; {safe[2:].strip()}", bullet_style))
        elif line.startswith("|") and set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        else:
            story.append(Paragraph(safe, body_style))

    doc.build(story)
    return buffer.getvalue()
