"""Lightweight feature importance explanation for LightGBM fraud predictions."""

from __future__ import annotations

from typing import Any


def explain_prediction(
    model: Any,
    feature_names: list[str],
    feature_values: dict[str, Any],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return top global-importance features alongside the transaction's observed values."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return []

    paired = sorted(
        zip(feature_names, importances),
        key=lambda x: float(x[1]),
        reverse=True,
    )[:top_k]

    return [
        {
            "feature": name,
            "importance": int(imp),
            "value": feature_values.get(name),
        }
        for name, imp in paired
    ]
