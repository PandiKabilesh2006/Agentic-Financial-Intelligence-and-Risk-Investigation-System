"""Document chunking utilities preserving metadata and source citations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from financial_intelligence.ingestion.document_loader import RawDocument


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    category: str
    source_url: str = ""
    chunk_index: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


def chunk_document(
    doc: RawDocument, chunk_size: int = 450, chunk_overlap: int = 75
) -> list[DocumentChunk]:
    """Split a document into overlapping word-window chunks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    words = doc.content.split()
    if not words:
        return []

    chunks: list[DocumentChunk] = []
    step = chunk_size - chunk_overlap
    idx = 0
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunk_text = " ".join(window)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc.doc_id}__c{idx:03d}",
                doc_id=doc.doc_id,
                title=doc.title,
                category=doc.category,
                source_url=doc.source_url,
                chunk_index=idx,
                text=chunk_text,
                metadata={**doc.metadata, "word_count": len(window)},
            )
        )
        idx += 1
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_corpus(
    docs: list[RawDocument], chunk_size: int = 450, chunk_overlap: int = 75
) -> list[DocumentChunk]:
    """Chunk an entire corpus of RawDocument objects."""
    all_chunks: list[DocumentChunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
