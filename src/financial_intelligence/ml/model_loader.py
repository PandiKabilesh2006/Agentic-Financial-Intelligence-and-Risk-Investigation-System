"""Train or load the LightGBM IEEE-CIS fraud detection model artifact."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from financial_intelligence.utils.exceptions import ModelArtifactError
from financial_intelligence.utils.helpers import ensure_dir
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)

NUMERIC_FEATURES = [
    "TransactionAmt",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "C7",
    "C8",
    "C9",
    "C10",
    "C11",
    "C12",
    "C13",
    "C14",
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
    "D10",
    "D11",
    "D15",
    "V45",
    "V53",
    "V54",
    "V75",
    "V82",
    "V83",
    "V87",
    "V91",
    "V127",
    "V130",
    "V131",
    "V156",
    "V187",
    "V189",
    "V201",
    "V207",
    "V217",
    "V228",
    "V243",
    "V257",
    "V258",
    "V261",
    "V283",
    "V285",
    "V294",
    "V307",
    "V308",
    "V310",
    "V312",
    "V317",
    "id_01",
    "id_02",
    "tx_hour",
    "email_match",
]

CATEGORICAL_FEATURES = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "DeviceType",
    "id_12",
    "id_15",
]


def prepare_feature_matrix(
    df: pd.DataFrame,
    category_maps: dict[str, dict[str, int]] | None = None,
    agg_stats: dict[str, dict[Any, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]], dict[str, dict[Any, float]]]:
    """Encode numeric, categorical, frequency, and group-aggregation features."""
    X = pd.DataFrame(index=df.index)
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            X[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(np.float32)
        else:
            X[col] = np.float32(0.0)

    amt = X["TransactionAmt"].clip(lower=0.0)
    X["TransactionAmt_log"] = np.log1p(amt).astype(np.float32)
    X["TransactionAmt_decimal"] = ((amt - np.floor(amt)) * 1000).round().astype(np.float32)
    c_cols = [f"C{i}" for i in range(1, 15)]
    X["C_sum"] = X[c_cols].sum(axis=1).astype(np.float32)
    X["D1_to_D15_diff"] = (X["D15"] - X["D1"]).astype(np.float32)
    X["tx_hour_sin"] = np.sin(2 * np.pi * X["tx_hour"] / 24.0).astype(np.float32)
    X["tx_hour_cos"] = np.cos(2 * np.pi * X["tx_hour"] / 24.0).astype(np.float32)

    # UID proxy combining card1 + addr1
    uid_series = X["card1"].astype(int).astype(str) + "_" + X["addr1"].astype(int).astype(str)

    if agg_stats is None:
        tmp = pd.DataFrame({"card1": X["card1"], "addr1": X["addr1"], "uid": uid_series, "amt": amt})
        agg_stats = {
            "card1_mean": tmp.groupby("card1")["amt"].mean().to_dict(),
            "card1_std": tmp.groupby("card1")["amt"].std().fillna(1.0).to_dict(),
            "card1_freq": tmp["card1"].value_counts().to_dict(),
            "addr1_freq": tmp["addr1"].value_counts().to_dict(),
            "uid_freq": tmp["uid"].value_counts().to_dict(),
            "uid_amt_mean": tmp.groupby("uid")["amt"].mean().to_dict(),
        }

    global_mean = float(amt.mean()) if len(amt) else 100.0
    c1_mean = X["card1"].map(lambda c: agg_stats["card1_mean"].get(c, global_mean)).astype(np.float32)
    c1_std = X["card1"].map(lambda c: agg_stats["card1_std"].get(c, 1.0)).clip(lower=1.0).astype(np.float32)
    uid_mean = uid_series.map(lambda u: agg_stats["uid_amt_mean"].get(u, global_mean)).astype(np.float32)

    X["amt_to_card1_mean"] = (amt / c1_mean.clip(lower=1.0)).astype(np.float32)
    X["amt_z_card1"] = ((amt - c1_mean) / c1_std).astype(np.float32)
    X["amt_to_uid_mean"] = (amt / uid_mean.clip(lower=1.0)).astype(np.float32)
    X["card1_freq"] = X["card1"].map(lambda c: agg_stats["card1_freq"].get(c, 1)).astype(np.float32)
    X["addr1_freq"] = X["addr1"].map(lambda a: agg_stats["addr1_freq"].get(a, 1)).astype(np.float32)
    X["uid_freq"] = uid_series.map(lambda u: agg_stats["uid_freq"].get(u, 1)).astype(np.float32)

    maps = dict(category_maps) if category_maps is not None else {}
    for col in CATEGORICAL_FEATURES:
        vals = (
            df[col].fillna("missing").astype(str)
            if col in df.columns
            else pd.Series(["missing"] * len(df), index=df.index)
        )
        if col not in maps:
            uniq = sorted(vals.unique().tolist())
            maps[col] = {v: i + 1 for i, v in enumerate(uniq)}
        mapping = maps[col]
        X[col] = vals.map(lambda v: mapping.get(v, 0)).astype(np.int32)

    return X, maps, agg_stats


def train_and_save_fraud_model(
    parquet_path: Path, model_path: Path, random_state: int = 42
) -> dict[str, Any]:
    """Train a high-capacity LightGBM classifier on full IEEE-CIS data with early stopping."""
    if not parquet_path.exists():
        raise ModelArtifactError(f"Preprocessed IEEE-CIS data not found at {parquet_path}")

    df = pd.read_parquet(parquet_path)
    y = df["isFraud"].astype(int)
    X, cat_maps, agg_stats = prepare_feature_matrix(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    model = LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=127,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        min_child_samples=50,
        reg_alpha=0.5,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
    )

    val_probs = model.predict_proba(X_val)[:, 1]
    roc_auc = float(roc_auc_score(y_val, val_probs))
    pr_auc = float(average_precision_score(y_val, val_probs))

    artifact = {
        "model": model,
        "feature_names": list(X.columns),
        "category_maps": cat_maps,
        "agg_stats": agg_stats,
        "metrics": {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "val_fraud_rate": round(float(y_val.mean()), 4),
            "best_iteration": int(getattr(model, "best_iteration_", 1500) or 1500),
        },
    }
    ensure_dir(model_path.parent)
    joblib.dump(artifact, model_path)
    logger.info(
        "Trained LightGBM fraud model (ROC-AUC=%.4f, PR-AUC=%.4f, best_iter=%s) -> %s",
        roc_auc,
        pr_auc,
        artifact["metrics"]["best_iteration"],
        model_path,
    )
    return artifact


def load_fraud_model(model_path: Path) -> dict[str, Any]:
    if not model_path.exists():
        raise ModelArtifactError(f"Model artifact not found at {model_path}")
    return joblib.load(model_path)
