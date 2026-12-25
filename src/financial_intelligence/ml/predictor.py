"""Fraud prediction interface with input validation and uncertainty disclaimer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from financial_intelligence.ml.explanation import explain_prediction
from financial_intelligence.ml.model_loader import load_fraud_model, prepare_feature_matrix


class FraudPredictionResult(BaseModel):
    fraud_probability: float
    risk_tier: str
    top_risk_signals: list[dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = (
        "Model probability is a statistical risk estimate from IEEE-CIS features, not proof of fraud."
    )


class FraudPredictor:
    def __init__(
        self,
        model_path: Path,
        high_threshold: float = 0.70,
        medium_threshold: float = 0.35,
    ) -> None:
        self.artifact = load_fraud_model(model_path)
        self.model = self.artifact["model"]
        self.feature_names = self.artifact["feature_names"]
        self.category_maps = self.artifact["category_maps"]
        self.agg_stats = self.artifact.get("agg_stats", {})
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def predict(self, transaction: dict[str, Any]) -> FraudPredictionResult:
        df = pd.DataFrame([transaction])
        if "tx_hour" not in df.columns and "TransactionDT" in df.columns:
            df["tx_hour"] = (pd.to_numeric(df["TransactionDT"], errors="coerce").fillna(0) // 3600) % 24
        if "email_match" not in df.columns:
            p_email = str(transaction.get("P_emaildomain", "missing"))
            r_email = str(transaction.get("R_emaildomain", "missing"))
            df["email_match"] = int(p_email == r_email)

        X, _, _ = prepare_feature_matrix(
            df, category_maps=self.category_maps, agg_stats=self.agg_stats
        )
        X = X[self.feature_names]
        prob = float(self.model.predict_proba(X)[0, 1])

        if prob >= self.high_threshold:
            tier = "HIGH"
        elif prob >= self.medium_threshold:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        signals = explain_prediction(self.model, self.feature_names, X.iloc[0].to_dict(), top_k=5)
        return FraudPredictionResult(
            fraud_probability=round(prob, 4),
            risk_tier=tier,
            top_risk_signals=signals,
        )
