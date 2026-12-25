"""PDF text extraction helper."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from financial_intelligence.utils.exceptions import DocumentIngestionError


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract text page-by-page from a PDF file."""
    try:
        reader = PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    except Exception as exc:
        raise DocumentIngestionError(f"Failed to read PDF {pdf_path}: {exc}") from exc
