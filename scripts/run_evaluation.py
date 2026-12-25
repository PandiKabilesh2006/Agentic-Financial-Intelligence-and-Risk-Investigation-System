"""CLI script to run the full evaluation benchmark."""

from __future__ import annotations

import json

from financial_intelligence.evaluation.benchmark import run_full_benchmark


def main() -> None:
    report = run_full_benchmark()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
