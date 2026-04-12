"""
Document Processing Service
Parses uploaded documents and chunks them using two strategies:

  • fixed   — sentence-aware fixed-size chunking (original, fast)
  • semantic — paragraph/topic-boundary chunking (higher quality for dense prose)

Semantic chunking groups sentences into chunks by detecting topic shifts via
cosine distance between consecutive sentence embeddings (no LLM needed).
Falls back to fixed chunking if embeddings are unavailable.
"""

import asyncio
import hashlib
import os
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from app.services.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class DocumentChunk:
    content: str
    metadata: Dict[str, Any]
    chunk_id: str
    doc_id: str
    filename: str = ""


class DocumentProcessor:
    """Parse and chunk uploaded documents for RAG indexing."""

    SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".md", ".docx", ".doc", ".csv", ".json"}

    def __init__(self):
        self.processed_docs: Dict[str, List[DocumentChunk]] = {}

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    async def process_document(
        self, content: bytes, filename: str, session_id: str
    ) -> Dict[str, Any]:
        doc_id = self._doc_id(content, filename)
        ext = os.path.splitext(filename)[1].lower()
        text = await self._extract_text(content, ext)

        return {
            "doc_id": doc_id,
            "filename": filename,
            "extension": ext,
            "size_bytes": len(content),
            "char_count": len(text),
            "session_id": session_id,
            "content": text,
        }

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        doc_id: str = "",
        filename: str = "",
        strategy: str = "fixed",
    ) -> List[DocumentChunk]:
        """
        strategy: "fixed"    → sentence-aware fixed-size chunking
                  "semantic" → cosine-distance topic-boundary chunking
        """
        text = self._clean_text(text)
        if strategy == "semantic":
            return self._semantic_chunks(text, chunk_size, doc_id, filename)
        return self._fixed_chunks(text, chunk_size, chunk_overlap, doc_id, filename)

    # ------------------------------------------------------------------ #
    #  Fixed chunking                                                      #
    # ------------------------------------------------------------------ #

    def _fixed_chunks(
        self,
        text: str,
        chunk_size: int,
        chunk_overlap: int,
        doc_id: str,
        filename: str,
    ) -> List[DocumentChunk]:
        sentences = self._split_sentences(text)
        chunks: List[DocumentChunk] = []
        current: List[str] = []
        current_len = 0
        idx = 0

        for sent in sentences:
            sent_len = len(sent)
            if current_len + sent_len > chunk_size and current:
                content = " ".join(current).strip()
                if content:
                    chunks.append(self._make_chunk(content, idx, doc_id, filename, chunk_size, strategy="fixed"))
                    idx += 1
                # Overlap: keep trailing sentences
                overlap_buf: List[str] = []
                overlap_len = 0
                for s in reversed(current):
                    if overlap_len < chunk_overlap:
                        overlap_buf.insert(0, s)
                        overlap_len += len(s)
                    else:
                        break
                current = overlap_buf
                current_len = overlap_len

            current.append(sent)
            current_len += sent_len

        if current:
            content = " ".join(current).strip()
            if content:
                chunks.append(self._make_chunk(content, idx, doc_id, filename, chunk_size, strategy="fixed"))

        logger.info("Fixed chunking: %d chunks from doc '%s'", len(chunks), doc_id)
        return chunks

    # ------------------------------------------------------------------ #
    #  Semantic chunking                                                   #
    # ------------------------------------------------------------------ #

    def _semantic_chunks(
        self,
        text: str,
        chunk_size: int,
        doc_id: str,
        filename: str,
    ) -> List[DocumentChunk]:
        """
        Group consecutive sentences into chunks based on cosine distance.
        When the semantic distance between adjacent sentences exceeds a
        threshold, a new chunk begins.  Falls back to fixed chunking if
        numpy is unavailable or the text is too short.
        """
        try:
            import numpy as np
        except ImportError:
            return self._fixed_chunks(text, chunk_size, 50, doc_id, filename)

        sentences = self._split_sentences(text)
        if len(sentences) < 4:
            return self._fixed_chunks(text, chunk_size, 50, doc_id, filename)

        # Build simple TF-IDF-like vectors using character n-grams (no deps)
        vecs = [self._char_ngram_vector(s) for s in sentences]

        # Compute cosine distances between consecutive sentences
        distances = []
        for i in range(len(vecs) - 1):
            a, b = np.array(vecs[i]), np.array(vecs[i + 1])
            norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
            if norm_a > 0 and norm_b > 0:
                cos_sim = float(np.dot(a, b) / (norm_a * norm_b))
            else:
                cos_sim = 0.0
            distances.append(1.0 - cos_sim)  # distance = 1 - similarity

        # Dynamic threshold: mean + 0.5 * std of distances
        if distances:
            threshold = float(np.mean(distances) + 0.5 * np.std(distances))
        else:
            threshold = 0.5

        # Build chunks: split at high-distance boundaries AND at chunk_size
        chunks: List[DocumentChunk] = []
        current: List[str] = []
        current_len = 0
        idx = 0

        for i, sent in enumerate(sentences):
            current.append(sent)
            current_len += len(sent)

            at_boundary = (i < len(distances) and distances[i] > threshold)
            over_size = current_len >= chunk_size

            if (at_boundary or over_size) and len(current) > 1:
                content = " ".join(current[:-1]).strip()
                if content:
                    chunks.append(
                        self._make_chunk(content, idx, doc_id, filename, chunk_size, strategy="semantic")
                    )
                    idx += 1
                current = [sent]
                current_len = len(sent)

        if current:
            content = " ".join(current).strip()
            if content:
                chunks.append(
                    self._make_chunk(content, idx, doc_id, filename, chunk_size, strategy="semantic")
                )

        logger.info(
            "Semantic chunking: %d chunks (threshold=%.3f) from doc '%s'",
            len(chunks), threshold, doc_id,
        )
        return chunks if chunks else self._fixed_chunks(text, chunk_size, 50, doc_id, filename)

    def _char_ngram_vector(self, text: str, n: int = 3, dim: int = 256) -> List[float]:
        """Lightweight character n-gram hash vector (no sklearn needed)."""
        vec = [0.0] * dim
        text_lower = text.lower()
        for i in range(len(text_lower) - n + 1):
            gram = text_lower[i : i + n]
            h = hash(gram) % dim
            vec[h] += 1.0
        return vec

    # ------------------------------------------------------------------ #
    #  Text extraction                                                     #
    # ------------------------------------------------------------------ #

    async def _extract_text(self, content: bytes, ext: str) -> str:
        if ext in (".txt", ".md"):
            return content.decode("utf-8", errors="ignore")
        if ext == ".pdf":
            return await self._pdf_text(content)
        if ext in (".docx", ".doc"):
            return await self._docx_text(content)
        if ext in (".csv", ".json"):
            return content.decode("utf-8", errors="ignore")
        return content.decode("utf-8", errors="ignore")

    async def _pdf_text(self, content: bytes) -> str:
        try:
            import pdfplumber, io
            parts = []
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        cleaned = self._clean_pdf_text(t)
                        if cleaned.strip():
                            parts.append(cleaned)
            text = "\n\n".join(parts)
            if len(text.strip()) >= 100:
                logger.info("PDF: extracted %d chars via pdfplumber", len(text))
                return text
        except Exception as exc:
            logger.warning("pdfplumber failed: %s — trying pypdf", exc)

        return await self._pdf_fallback(content)

    async def _pdf_fallback(self, content: bytes) -> str:
        try:
            import pypdf, io
            reader = pypdf.PdfReader(io.BytesIO(content))
            parts = [
                self._clean_pdf_text(p.extract_text())
                for p in reader.pages
                if p.extract_text()
            ]
            return "\n\n".join(parts)
        except Exception as exc:
            return f"Error extracting PDF: {exc}"

    def _clean_pdf_text(self, text: str) -> str:
        if not text:
            return ""
        patterns = [
            r"%PDF-[\d\.]+", r"/Title\s*\([^)]*\)", r"/Author\s*\([^)]*\)",
            r"<<[^>]*>>", r"\d+\s+\d+\s+obj", r"endobj", r"stream\s*$",
            r"^endstream", r"xref", r"trailer", r"startxref", r"%%EOF",
        ]
        cleaned = text
        for p in patterns:
            cleaned = re.sub(p, "", cleaned, flags=re.MULTILINE | re.IGNORECASE)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned = re.sub(r" {2,}", " ", cleaned)
        lines = [l for l in cleaned.split("\n") if not re.match(r"^\s*\d+\s*$", l)]
        return "\n".join(lines).strip()

    async def _docx_text(self, content: bytes) -> str:
        try:
            import docx, io
            doc = docx.Document(io.BytesIO(content))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as exc:
            return f"Error extracting DOCX: {exc}"

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _split_sentences(self, text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in parts if s.strip()]

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s.,!?;:\'\"-()]", "", text)
        return text.strip()

    def _make_chunk(
        self,
        content: str,
        index: int,
        doc_id: str,
        filename: str,
        chunk_size: int,
        strategy: str,
    ) -> DocumentChunk:
        return DocumentChunk(
            content=content,
            metadata={
                "chunk_index": index,
                "chunk_size": chunk_size,
                "strategy": strategy,
            },
            chunk_id=f"{doc_id}_chunk_{index}",
            doc_id=doc_id,
            filename=filename,
        )

    @staticmethod
    def _doc_id(content: bytes, filename: str) -> str:
        return hashlib.sha256(content + filename.encode()).hexdigest()[:16]
