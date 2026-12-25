"""Read-only SQLite connection helper."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def get_readonly_connection(db_path: Path, timeout_seconds: float = 5.0) -> sqlite3.Connection:
    """Open SQLite in strict read-only URI mode."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found at {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout_seconds)
    conn.row_factory = sqlite3.Row
    return conn
