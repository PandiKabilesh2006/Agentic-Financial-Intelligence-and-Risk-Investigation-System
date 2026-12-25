"""Python statistical analytics tool for Olist merchant risk (recent vs baseline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from financial_intelligence.database.connection import get_readonly_connection


def analyze_merchant_risk(db_path: Path, seller_id: str | None = None) -> dict[str, Any]:
    """Compare recent 60-day window vs earlier baseline for a seller (or top risky sellers)."""
    query = """
    SELECT
        oi.seller_id,
        o.order_id,
        o.order_status,
        o.order_purchase_timestamp,
        oi.price,
        oi.freight_value,
        p.payment_type,
        p.payment_installments,
        p.payment_value,
        r.review_score,
        r.review_comment_message
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    LEFT JOIN order_payments p ON o.order_id = p.order_id
    LEFT JOIN order_reviews r ON o.order_id = r.order_id
    """
    with get_readonly_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn)

    if df.empty:
        return {"tool": "merchant_analytics", "found": False, "message": "No order data available."}

    df["ts"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
    max_ts = df["ts"].max()
    cutoff = max_ts - pd.Timedelta(days=60)

    if seller_id is None:
        # Identify highest-risk seller in the recent window
        recent = df[df["ts"] >= cutoff]
        agg = (
            recent.groupby("seller_id")
            .agg(
                recent_orders=("order_id", "nunique"),
                canceled_or_unavail=("order_status", lambda s: int(s.isin(["canceled", "unavailable"]).sum())),
                avg_review=("review_score", "mean"),
                avg_order_value=("payment_value", "mean"),
            )
            .reset_index()
        )
        agg["cancel_rate"] = agg["canceled_or_unavail"] / agg["recent_orders"].clip(lower=1)
        # Filter to sellers with meaningful recent volume (>= 5 orders) when available
        meaningful = agg[agg["recent_orders"] >= 5]
        ranked_pool = meaningful if not meaningful.empty else agg
        ranked_pool = ranked_pool.sort_values(["cancel_rate", "recent_orders", "avg_review"], ascending=[False, False, True])
        return {
            "tool": "merchant_analytics",
            "found": True,
            "scope": "top_risky_sellers_recent_60d",
            "cutoff_date": str(cutoff.date()),
            "top_sellers": ranked_pool.head(5).round(3).to_dict(orient="records"),
        }

    sdf = df[df["seller_id"] == seller_id]
    if sdf.empty:
        return {
            "tool": "merchant_analytics",
            "found": False,
            "seller_id": seller_id,
            "message": f"Seller '{seller_id}' not found in Olist database.",
        }

    recent = sdf[sdf["ts"] >= cutoff]
    baseline = sdf[sdf["ts"] < cutoff]

    def _stats(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"orders": 0, "cancel_rate": 0.0, "avg_aov": 0.0, "avg_installments": 0.0, "avg_review": None}
        n_orders = int(sub["order_id"].nunique())
        bad = int(sub["order_status"].isin(["canceled", "unavailable"]).sum())
        return {
            "orders": n_orders,
            "cancel_rate": round(bad / max(len(sub), 1), 4),
            "avg_aov": round(float(sub["payment_value"].mean()), 2),
            "avg_installments": round(float(sub["payment_installments"].mean()), 2),
            "avg_review": round(float(sub["review_score"].mean()), 2),
        }

    neg_reviews = (
        recent[recent["review_score"] <= 2]["review_comment_message"]
        .dropna()
        .loc[lambda s: s.str.len() > 0]
        .head(3)
        .tolist()
    )

    return {
        "tool": "merchant_analytics",
        "found": True,
        "seller_id": seller_id,
        "cutoff_date": str(cutoff.date()),
        "baseline_stats": _stats(baseline),
        "recent_60d_stats": _stats(recent),
        "sample_negative_reviews": neg_reviews,
    }
