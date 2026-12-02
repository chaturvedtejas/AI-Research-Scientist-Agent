"""FAISS + Sentence Transformers vector store for grounded paper chunk retrieval."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.database.repository import ResearchRepository
from backend.models.schemas import PaperRecord, ProcessedPaper

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_words: int = 280, overlap_words: int = 45) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]
    chunks: list[str] = []
    step = max(50, chunk_words - overlap_words)
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_words])
        chunks.append(piece)
        if start + chunk_words >= len(words):
            break
    return chunks


class PaperVectorStore:
    """Thread-safe FAISS IndexIDMap(IndexFlatIP) backed by BAAI/bge-small-en-v1.5."""

    def __init__(self, faiss_dir: Path, repository: ResearchRepository, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.faiss_dir = faiss_dir
        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.faiss_dir / "papers.index"
        self.repository = repository
        self.model_name = model_name
        self._lock = threading.Lock()
        self._embedder: SentenceTransformer | None = None
        self._index: faiss.IndexIDMap | None = None
        self._next_id = 1

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info("Loading HuggingFace embedding model %s on CPU...", self.model_name)
            self._embedder = SentenceTransformer(self.model_name, device="cpu")
        return self._embedder

    def _get_index(self) -> faiss.IndexIDMap:
        if self._index is None:
            if self.index_path.exists():
                self._index = faiss.read_index(str(self.index_path))
                if self._index.ntotal > 0:
                    ids = faiss.vector_to_array(self._index.id_map)
                    self._next_id = int(ids.max()) + 1
            else:
                dim = self._get_embedder().get_sentence_embedding_dimension()
                base = faiss.IndexFlatIP(dim)
                self._index = faiss.IndexIDMap(base)
        return self._index

    def index_processed_paper(self, paper: PaperRecord, processed: ProcessedPaper) -> int:
        texts_to_embed: list[str] = []
        raw_records: list[dict[str, Any]] = []

        for sec in processed.sections:
            pieces = chunk_text(sec.content)
            for idx, piece in enumerate(pieces):
                texts_to_embed.append(f"[Paper: {paper.title} | Section: {sec.section_name}] {piece}")
                raw_records.append(
                    {
                        "chunk_id": f"{paper.paper_id}_{sec.section_name}_{idx}",
                        "paper_id": paper.paper_id,
                        "section_name": sec.section_name,
                        "page_number": sec.page_start,
                        "content": piece,
                    }
                )

        if not texts_to_embed:
            return 0

        embedder = self._get_embedder()
        vectors = embedder.encode(texts_to_embed, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

        with self._lock:
            index = self._get_index()
            ids = np.arange(self._next_id, self._next_id + len(raw_records), dtype=np.int64)
            self._next_id += len(raw_records)
            for rec, fid in zip(raw_records, ids.tolist()):
                rec["faiss_id"] = fid
            index.add_with_ids(vectors, ids)
            faiss.write_index(index, str(self.index_path))
            self.repository.save_chunks(raw_records)

        return len(raw_records)

    def search(self, query: str, paper_ids: list[str] | None = None, top_k: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            index = self._get_index()
            if index.ntotal == 0:
                return []
            embedder = self._get_embedder()
            q_vec = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            fetch_k = min(max(top_k * 5, 30), int(index.ntotal))
            scores, id_matrix = index.search(q_vec, fetch_k)

        candidate_ids = [int(fid) for fid in id_matrix[0] if fid != -1]
        score_map = {int(fid): float(sc) for fid, sc in zip(id_matrix[0], scores[0]) if fid != -1}
        rows = self.repository.get_chunks_by_faiss_ids(candidate_ids, paper_ids=paper_ids)
        for r in rows:
            r["score"] = score_map.get(r["faiss_id"], 0.0)
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:top_k]
