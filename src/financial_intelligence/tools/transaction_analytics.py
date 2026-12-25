"""Python statistical analytics tool for IEEE-CIS transaction fraud patterns."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def analyze_ieee_transactions(parquet_path: Path) -> dict[str, Any]:
    """Compute fraud rate breakdowns across ProductCD, card6, DeviceType, and TransactionAmt."""
    if not parquet_path.exists():
        return {"tool": "transaction_analytics", "found": False, "message": "IEEE-CIS parquet not found."}

    df = pd.read_parquet(parquet_path)
    overall_rate = float(df["isFraud"].mean())

    by_product = (
        df.groupby("ProductCD")["isFraud"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "fraud_rate"})
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )
    by_card6 = (
        df.groupby("card6")["isFraud"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "fraud_rate"})
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )
    by_device = (
        df.groupby("DeviceType")["isFraud"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "fraud_rate"})
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )

    fraud_amt = float(df.loc[df["isFraud"] == 1, "TransactionAmt"].mean())
    legit_amt = float(df.loc[df["isFraud"] == 0, "TransactionAmt"].mean())

    return {
        "tool": "transaction_analytics",
        "found": True,
        "total_transactions": int(len(df)),
        "overall_fraud_rate": round(overall_rate, 4),
        "avg_fraud_amount": round(fraud_amt, 2),
        "avg_legit_amount": round(legit_amt, 2),
        "by_product_cd": by_product,
        "by_card_type": by_card6,
        "by_device_type": by_device,
    }
