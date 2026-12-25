"""Financial domain query rewriter for improved recall."""

from __future__ import annotations

import re

SYNONYM_EXPANSIONS = {
    "chargeback": "chargeback dispute item not received unauthorized transaction",
    "ato": "account takeover unfamiliar device credential stuffing",
    "cnp": "card-not-present email mismatch velocity",
    "aml": "anti-money laundering structuring smurfing transaction laundering",
    "kyc": "know your customer due diligence verification",
    "merchant": "merchant seller cancellation rate review score fulfillment",
    "fraud": "fraudulent transaction anomaly risk score",
}


def rewrite_query(query: str) -> str:
    """Expand abbreviations and key financial risk terms while preserving original query."""
    cleaned = re.sub(r"\s+", " ", query).strip()
    lower = cleaned.lower()
    expansions: list[str] = []
    for key, extra in SYNONYM_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(key)}\b", lower):
            expansions.append(extra)
    if not expansions:
        return cleaned
    return f"{cleaned} ({' '.join(expansions)})"
