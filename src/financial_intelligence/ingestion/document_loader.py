"""Document loader for Markdown, text, HTML, and PDF financial documentation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from financial_intelligence.ingestion.pdf_loader import extract_pdf_text
from financial_intelligence.utils.helpers import clean_whitespace, stable_hash
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


class RawDocument(BaseModel):
    doc_id: str
    title: str
    source_path: str
    source_url: str = ""
    category: str = "financial_risk"
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract simple key: value metadata block from top of markdown if present."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, flags=re.DOTALL)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, match.group(2)


def load_documents_from_dir(docs_dir: Path) -> list[RawDocument]:
    """Load all supported documents (.md, .txt, .html, .htm, .pdf) from a directory."""
    if not docs_dir.exists():
        logger.warning("Documents directory does not exist: %s", docs_dir)
        return []

    documents: list[RawDocument] = []
    supported = {".md", ".txt", ".html", ".htm", ".pdf"}

    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue

        suffix = path.suffix.lower()
        meta: dict[str, str] = {}

        if suffix in {".md", ".txt"}:
            raw_text = path.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw_text)
        elif suffix in {".html", ".htm"}:
            html_text = path.read_text(encoding="utf-8")
            soup = BeautifulSoup(html_text, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            body = soup.get_text(separator="\n")
        elif suffix == ".pdf":
            body = extract_pdf_text(path)
        else:
            continue

        cleaned = clean_whitespace(body)
        if not cleaned:
            continue

        doc_id = meta.get("doc_id") or f"{path.stem}_{stable_hash(str(path))}"
        title = meta.get("title") or path.stem.replace("_", " ").title()
        category = meta.get("category", "financial_risk")
        source_url = meta.get("source_url", "")

        documents.append(
            RawDocument(
                doc_id=doc_id,
                title=title,
                source_path=str(path),
                source_url=source_url,
                category=category,
                content=cleaned,
                metadata={
                    "filename": path.name,
                    "format": suffix.lstrip("."),
                    **meta,
                },
            )
        )

    logger.info("Loaded %d documents from %s", len(documents), docs_dir)
    return documents
