"""PDF download, PyMuPDF section/equation extraction, and safe URL validation."""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
from pathlib import Path
from urllib.parse import urlparse

import fitz  # PyMuPDF
import httpx

from backend.models.schemas import EquationItem, ExtractedSection, PaperRecord, ProcessedPaper

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 20 * 1024 * 1024  # 20 MB cap for safety and memory bounds

SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"^\s*(abstract)\b[:.\s]*$", re.IGNORECASE)),
    ("introduction", re.compile(r"^\s*(\d+\.?\s*)?(introduction|background)\b", re.IGNORECASE)),
    ("related_work", re.compile(r"^\s*(\d+\.?\s*)?(related\s+work|prior\s+work|literature\s+review)\b", re.IGNORECASE)),
    ("methodology", re.compile(r"^\s*(\d+\.?\s*)?(method|methodology|approach|proposed\s+method|framework|model\s+architecture)\b", re.IGNORECASE)),
    ("experimental_setup", re.compile(r"^\s*(\d+\.?\s*)?(experiment(al)?\s+setup|experiments|implementation\s+details|datasets)\b", re.IGNORECASE)),
    ("results", re.compile(r"^\s*(\d+\.?\s*)?(results|evaluation|empirical\s+results|findings|ablation)\b", re.IGNORECASE)),
    ("limitations", re.compile(r"^\s*(\d+\.?\s*)?(limitations|broader\s+impact|threats\s+to\s+validity)\b", re.IGNORECASE)),
    ("conclusion", re.compile(r"^\s*(\d+\.?\s*)?(conclusion|conclusions|discussion\s+and\s+conclusion|future\s+work)\b", re.IGNORECASE)),
    ("references", re.compile(r"^\s*(references|bibliography)\b", re.IGNORECASE)),
]

EQUATION_LINE_RE = re.compile(
    r"(=|\\sum|\\frac|\\mathcal|\\mathbb|∑|∏|∈|∀|∃|argmin|argmax|softmax|\(\d+\)\s*$)"
)


def is_safe_public_url(url: str) -> bool:
    """Validate URL scheme and reject private/loopback/link-local hosts to prevent SSRF."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        hostname = parsed.hostname.lower()
        if hostname in {"localhost", "127.0.0.1", "::1"} or hostname.endswith(".local"):
            return False
        infos = socket.getaddrinfo(hostname, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        return True
    except Exception:
        return False


def extract_equations_from_pages(pages: list[tuple[int, str]]) -> list[EquationItem]:
    equations: list[EquationItem] = []
    seen: set[str] = set()
    for page_num, text in pages:
        for line in text.splitlines():
            clean = " ".join(line.split())
            if 12 <= len(clean) <= 240 and EQUATION_LINE_RE.search(clean):
                if any(ch in clean for ch in ("=", "∑", "\\frac", "\\sum", "argmin", "argmax")):
                    if clean not in seen:
                        seen.add(clean)
                        equations.append(
                            EquationItem(
                                latex_or_raw=clean,
                                meaning="Extracted mathematical expression from paper body (requires contextual analysis).",
                                page_number=page_num,
                            )
                        )
            if len(equations) >= 12:
                return equations
    return equations


def split_sections_with_pages(pages: list[tuple[int, str]]) -> tuple[list[ExtractedSection], list[str]]:
    """Split extracted PDF pages into structured academic sections with page ranges."""
    current_section = "preamble"
    section_buffers: dict[str, list[str]] = {}
    section_pages: dict[str, list[int]] = {}

    for page_num, text in pages:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            matched_section: str | None = None
            if len(line) <= 75:
                for sec_name, pattern in SECTION_PATTERNS:
                    if pattern.match(line):
                        matched_section = sec_name
                        break
            if matched_section:
                current_section = matched_section
                continue

            section_buffers.setdefault(current_section, []).append(line)
            section_pages.setdefault(current_section, []).append(page_num)

    sections: list[ExtractedSection] = []
    references_raw: list[str] = []

    ordered_names = [
        "abstract",
        "introduction",
        "related_work",
        "methodology",
        "experimental_setup",
        "results",
        "limitations",
        "conclusion",
        "preamble",
    ]
    for name in ordered_names:
        lines = section_buffers.get(name)
        if not lines:
            continue
        content = "\n".join(lines).strip()
        if name == "preamble" and len(content) < 80:
            continue
        pgs = section_pages.get(name, [1])
        sections.append(
            ExtractedSection(
                section_name=name,
                content=content[:18000],
                page_start=min(pgs),
                page_end=max(pgs),
            )
        )

    if "references" in section_buffers:
        ref_text = "\n".join(section_buffers["references"])
        ref_lines = [r.strip() for r in re.split(r"\n(?=\[\d+\]|\d+\.)", ref_text) if len(r.strip()) > 20]
        references_raw = ref_lines[:40]

    return sections, references_raw


class PDFProcessorService:
    """Downloads open-access PDFs safely and extracts structured text via PyMuPDF."""

    def __init__(self, pdf_dir: Path):
        self.pdf_dir = pdf_dir
        self.pdf_dir.mkdir(parents=True, exist_ok=True)

    async def download_pdf(self, paper: PaperRecord) -> Path | None:
        if not paper.pdf_url:
            return None
        target = (self.pdf_dir / f"{paper.paper_id}.pdf").resolve()
        if not str(target).startswith(str(self.pdf_dir.resolve())):
            return None
        if target.exists() and target.stat().st_size > 1024:
            return target
        if not is_safe_public_url(paper.pdf_url):
            logger.warning("Blocked unsafe PDF URL for paper %s: %s", paper.paper_id, paper.pdf_url)
            return None

        try:
            async with httpx.AsyncClient(
                headers={"User-Agent": "ResearchMindAI/1.0"},
                follow_redirects=True,
                timeout=20.0,
            ) as client:
                resp = await client.get(paper.pdf_url)
                resp.raise_for_status()
                content = resp.content
                if len(content) > MAX_PDF_BYTES or not content.startswith(b"%PDF"):
                    logger.warning("Invalid or oversized PDF payload for %s", paper.paper_id)
                    return None
                target.write_bytes(content)
                return target
        except Exception as exc:
            logger.warning("PDF download failed for %s (%s): %s", paper.paper_id, paper.pdf_url, exc)
            return None

    def parse_pdf_file(self, pdf_path: Path, paper: PaperRecord) -> ProcessedPaper:
        pages: list[tuple[int, str]] = []
        with fitz.open(pdf_path) as doc:
            page_count = len(doc)
            for idx, page in enumerate(doc, start=1):
                if idx > 30:  # Bound long appendices
                    break
                text = page.get_text("text", sort=True)
                if text.strip():
                    pages.append((idx, text))

        sections, references_raw = split_sections_with_pages(pages)
        equations = extract_equations_from_pages(pages)
        if paper.abstract and not any(s.section_name == "abstract" for s in sections):
            sections.insert(0, ExtractedSection(section_name="abstract", content=paper.abstract, page_start=1, page_end=1))

        return ProcessedPaper(
            paper_id=paper.paper_id,
            extraction_source="full_pdf" if sections else "abstract_only",
            local_pdf_path=str(pdf_path),
            page_count=page_count,
            sections=sections,
            equations_raw=equations,
            references_raw=references_raw,
            extraction_notes=f"Extracted {len(sections)} sections across {page_count} pages via PyMuPDF.",
        )

    async def process_paper(self, paper: PaperRecord) -> ProcessedPaper:
        pdf_path = await self.download_pdf(paper)
        if pdf_path is not None:
            try:
                return self.parse_pdf_file(pdf_path, paper)
            except Exception as exc:
                logger.warning("PyMuPDF parse failed for %s: %s", paper.paper_id, exc)

        fallback_sections = []
        if paper.abstract:
            fallback_sections.append(
                ExtractedSection(section_name="abstract", content=paper.abstract, page_start=1, page_end=1)
            )
        return ProcessedPaper(
            paper_id=paper.paper_id,
            extraction_source="abstract_only",
            local_pdf_path=None,
            page_count=0,
            sections=fallback_sections,
            equations_raw=[],
            references_raw=[],
            extraction_notes="PDF unavailable or restricted; fell back safely to verified abstract metadata.",
        )
