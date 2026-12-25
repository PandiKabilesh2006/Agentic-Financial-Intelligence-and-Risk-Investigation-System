"""Fraud prediction tool wrapping the LightGBM IEEE-CIS classifier."""

from __future__ import annotations

from typing import Any

from financial_intelligence.ml.predictor import FraudPredictor


def run_fraud_prediction(predictor: FraudPredictor, transaction: dict[str, Any]) -> dict[str, Any]:
    res = predictor.predict(transaction)
    return {
        "tool": "fraud_prediction",
        **res.model_dump(),
    }
