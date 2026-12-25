"""Load and chunk financial documentation into processed JSONL."""

from __future__ import annotations

from financial_intelligence.ingestion.document_loader import load_documents_from_dir
from financial_intelligence.utils.config import load_config
from financial_intelligence.utils.helpers import save_json
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    cfg = load_config()
    docs = load_documents_from_dir(cfg.paths.raw_docs_dir)
    out_path = cfg.paths.processed_docs_dir / "documents.json"
    save_json([d.model_dump() for d in docs], out_path)
    logger.info("Saved %d processed documents to %s", len(docs), out_path)


if __name__ == "__main__":
    main()
