"""Real academic paper search across OpenAlex, arXiv, and Semantic Scholar APIs."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from typing import Iterable
from urllib.parse import quote_plus

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.models.schemas import PaperRecord

logger = logging.getLogger(__name__)

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", title.lower()).strip()


def make_paper_id(doi: str | None, arxiv_id: str | None, title: str) -> str:
    if doi:
        key = f"doi:{doi.lower().strip()}"
    elif arxiv_id:
        key = f"arxiv:{arxiv_id.lower().strip()}"
    else:
        key = f"title:{normalize_title(title)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    max_pos = 0
    for positions in inverted_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    words = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                words[pos] = word
    return " ".join(w for w in words if w).strip()


def score_relevance(paper: PaperRecord, queries: list[str]) -> float:
    query_tokens = set()
    for q in queries:
        query_tokens.update(t for t in re.findall(r"[a-z0-9]{3,}", q.lower()))
    if not query_tokens:
        return 0.0

    title_lower = paper.title.lower()
    abstract_lower = paper.abstract.lower()
    title_hits = sum(1 for tok in query_tokens if tok in title_lower)
    abstract_hits = sum(1 for tok in query_tokens if tok in abstract_lower)

    coverage = (2.0 * title_hits + abstract_hits) / (2.5 * len(query_tokens))
    citation_bonus = min(0.20, (paper.citation_count ** 0.5) / 150.0) if paper.citation_count > 0 else 0.0
    oa_bonus = 0.08 if paper.pdf_url else 0.0
    recency_bonus = 0.05 if (paper.year or 0) >= 2021 else 0.0
    return round(min(1.0, coverage + citation_bonus + oa_bonus + recency_bonus), 4)


class AcademicSearchService:
    """Queries OpenAlex, arXiv, and Semantic Scholar with deduplication and ranking."""

    def __init__(self, openalex_email: str = "researcher@example.com", semantic_scholar_api_key: str = ""):
        self.openalex_email = openalex_email
        self.semantic_scholar_api_key = semantic_scholar_api_key

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    async def _get_json(self, client: httpx.AsyncClient, url: str, headers: dict[str, str] | None = None) -> dict:
        resp = await client.get(url, headers=headers, timeout=20.0)
        resp.raise_for_status()
        return resp.json()

    async def search_openalex(self, client: httpx.AsyncClient, query: str, per_page: int = 8) -> list[PaperRecord]:
        encoded = quote_plus(query)
        url = (
            f"https://api.openalex.org/works?search={encoded}&per-page={per_page}"
            f"&filter=has_abstract:true&mailto={quote_plus(self.openalex_email)}"
        )
        try:
            data = await self._get_json(client, url)
        except Exception as exc:
            logger.warning("OpenAlex search failed for '%s': %s", query, exc)
            return []

        results: list[PaperRecord] = []
        for item in data.get("results", []):
            title = (item.get("title") or "").strip()
            if not title:
                continue
            doi_raw = item.get("doi") or ""
            doi = doi_raw.replace("https://doi.org/", "").strip() or None
            oa = item.get("best_oa_location") or {}
            pdf_url = oa.get("pdf_url")
            landing_url = oa.get("landing_page_url") or item.get("id") or (f"https://doi.org/{doi}" if doi else "")
            if not landing_url:
                continue
            authors = [
                a.get("author", {}).get("display_name", "")
                for a in item.get("authorships", [])
                if a.get("author", {}).get("display_name")
            ]
            venue = ((item.get("primary_location") or {}).get("source") or {}).get("display_name")
            abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            arxiv_id = None
            ids = item.get("ids") or {}
            if "arxiv" in str(ids.get("arxiv", "")):
                arxiv_id = str(ids["arxiv"]).split("/")[-1]
            results.append(
                PaperRecord(
                    paper_id=make_paper_id(doi, arxiv_id, title),
                    title=title,
                    authors=authors[:12],
                    year=item.get("publication_year"),
                    published_date=item.get("publication_date"),
                    venue=venue,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    source_provider="openalex",
                    source_url=landing_url,
                    pdf_url=pdf_url,
                    abstract=abstract,
                    citation_count=int(item.get("cited_by_count") or 0),
                )
            )
        return results

    async def search_arxiv(self, client: httpx.AsyncClient, query: str, max_results: int = 8) -> list[PaperRecord]:
        terms = [t for t in re.findall(r"[A-Za-z0-9\-]+", query) if len(t) > 2][:8]
        if not terms:
            return []
        search_expr = "+AND+".join(f"all:{quote_plus(t)}" for t in terms[:5])
        url = (
            f"https://export.arxiv.org/api/query?search_query={search_expr}"
            f"&start=0&max_results={max_results}&sortBy=relevance&sortOrder=descending"
        )
        try:
            resp = await client.get(url, timeout=20.0)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except Exception as exc:
            logger.warning("arXiv search failed for '%s': %s", query, exc)
            return []

        results: list[PaperRecord] = []
        for entry in root.findall("atom:entry", ATOM_NS):
            title_el = entry.find("atom:title", ATOM_NS)
            summary_el = entry.find("atom:summary", ATOM_NS)
            id_el = entry.find("atom:id", ATOM_NS)
            published_el = entry.find("atom:published", ATOM_NS)
            if title_el is None or id_el is None:
                continue
            title = " ".join((title_el.text or "").split())
            abstract = " ".join(((summary_el.text if summary_el is not None else "") or "").split())
            abs_url = (id_el.text or "").strip()
            arxiv_id = abs_url.split("/abs/")[-1] if "/abs/" in abs_url else abs_url.split("/")[-1]
            arxiv_id_clean = re.sub(r"v\d+$", "", arxiv_id)
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            authors = [
                (a.find("atom:name", ATOM_NS).text or "").strip()
                for a in entry.findall("atom:author", ATOM_NS)
                if a.find("atom:name", ATOM_NS) is not None
            ]
            pub_date = (published_el.text or "")[:10] if published_el is not None else None
            year = int(pub_date[:4]) if pub_date and pub_date[:4].isdigit() else None
            doi_el = entry.find("arxiv:doi", ATOM_NS)
            doi = (doi_el.text or "").strip() if doi_el is not None else None
            results.append(
                PaperRecord(
                    paper_id=make_paper_id(doi, arxiv_id_clean, title),
                    title=title,
                    authors=authors[:12],
                    year=year,
                    published_date=pub_date,
                    venue="arXiv",
                    doi=doi,
                    arxiv_id=arxiv_id_clean,
                    source_provider="arxiv",
                    source_url=abs_url,
                    pdf_url=pdf_url,
                    abstract=abstract,
                    citation_count=0,
                )
            )
        return results

    async def search_semantic_scholar(self, client: httpx.AsyncClient, query: str, limit: int = 8) -> list[PaperRecord]:
        fields = "paperId,title,abstract,year,publicationDate,venue,authors,citationCount,externalIds,openAccessPdf,url"
        url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={quote_plus(query)}&limit={limit}&fields={fields}"
        headers = {"x-api-key": self.semantic_scholar_api_key} if self.semantic_scholar_api_key else None
        try:
            data = await self._get_json(client, url, headers=headers)
        except Exception as exc:
            logger.warning("Semantic Scholar search failed for '%s': %s", query, exc)
            return []

        results: list[PaperRecord] = []
        for item in data.get("data", []):
            title = (item.get("title") or "").strip()
            if not title:
                continue
            ext = item.get("externalIds") or {}
            doi = ext.get("DOI")
            arxiv_id = ext.get("ArXiv")
            oa_pdf = (item.get("openAccessPdf") or {}).get("url")
            if not oa_pdf and arxiv_id:
                oa_pdf = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            source_url = item.get("url") or (f"https://doi.org/{doi}" if doi else "")
            if not source_url:
                continue
            authors = [a.get("name", "") for a in (item.get("authors") or []) if a.get("name")]
            results.append(
                PaperRecord(
                    paper_id=make_paper_id(doi, arxiv_id, title),
                    title=title,
                    authors=authors[:12],
                    year=item.get("year"),
                    published_date=item.get("publicationDate"),
                    venue=item.get("venue") or None,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    source_provider="semantic_scholar",
                    source_url=source_url,
                    pdf_url=oa_pdf,
                    abstract=(item.get("abstract") or "").strip(),
                    citation_count=int(item.get("citationCount") or 0),
                )
            )
        return results

    @staticmethod
    def deduplicate_papers(candidates: Iterable[PaperRecord]) -> list[PaperRecord]:
        merged: list[PaperRecord] = []
        seen_ids: dict[str, int] = {}
        seen_norm_titles: list[tuple[str, int]] = []

        for p in candidates:
            norm = normalize_title(p.title)
            match_idx: int | None = None
            if p.paper_id in seen_ids:
                match_idx = seen_ids[p.paper_id]
            else:
                for prev_norm, idx in seen_norm_titles:
                    if prev_norm == norm or SequenceMatcher(None, prev_norm, norm).ratio() >= 0.93:
                        match_idx = idx
                        break

            if match_idx is None:
                idx = len(merged)
                merged.append(p)
                seen_ids[p.paper_id] = idx
                seen_norm_titles.append((norm, idx))
            else:
                existing = merged[match_idx]
                if not existing.pdf_url and p.pdf_url:
                    existing.pdf_url = p.pdf_url
                if not existing.doi and p.doi:
                    existing.doi = p.doi
                if not existing.arxiv_id and p.arxiv_id:
                    existing.arxiv_id = p.arxiv_id
                if len(p.abstract) > len(existing.abstract):
                    existing.abstract = p.abstract
                if p.citation_count > existing.citation_count:
                    existing.citation_count = p.citation_count
                if not existing.venue and p.venue:
                    existing.venue = p.venue

        return merged

    async def discover_papers(self, queries: list[str], max_papers: int = 8) -> list[PaperRecord]:
        queries = [q.strip() for q in queries if q.strip()][:4]
        if not queries:
            return []

        all_candidates: list[PaperRecord] = []
        async with httpx.AsyncClient(
            headers={"User-Agent": f"ResearchMindAI/1.0 (mailto:{self.openalex_email})"},
            follow_redirects=True,
        ) as client:
            tasks = []
            for q in queries[:3]:
                tasks.append(self.search_openalex(client, q, per_page=6))
                tasks.append(self.search_arxiv(client, q, max_results=6))
            # Add Semantic Scholar on primary query to respect unauthenticated rate limit
            tasks.append(self.search_semantic_scholar(client, queries[0], limit=8))

            batches = await asyncio.gather(*tasks, return_exceptions=True)
            for batch in batches:
                if isinstance(batch, list):
                    all_candidates.extend(batch)

        deduped = self.deduplicate_papers(all_candidates)
        for p in deduped:
            p.relevance_score = score_relevance(p, queries)

        deduped.sort(key=lambda p: (p.relevance_score, p.citation_count, 1 if p.pdf_url else 0), reverse=True)
        selected = deduped[:max_papers]
        for idx, paper in enumerate(selected, start=1):
            paper.citation_key = f"P{idx}"
        return selected
