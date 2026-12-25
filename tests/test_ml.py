from pathlib import Path

from financial_intelligence.ingestion.data_loader import generate_synthetic_ieee_data
from financial_intelligence.ingestion.preprocessing import preprocess_ieee_cis
from financial_intelligence.ml.model_loader import train_and_save_fraud_model
from financial_intelligence.ml.predictor import FraudPredictor


def test_fraud_model_train_and_predict(tmp_path: Path) -> None:
    df = generate_synthetic_ieee_data(n_rows=600)
    parquet_path = preprocess_ieee_cis(df, tmp_path / "ieee.parquet")
    model_path = tmp_path / "model.joblib"

    artifact = train_and_save_fraud_model(parquet_path, model_path)
    assert artifact["metrics"]["roc_auc"] > 0.5

    predictor = FraudPredictor(model_path)
    res = predictor.predict(
        {
            "TransactionAmt": 950.0,
            "ProductCD": "C",
            "card4": "visa",
            "card6": "credit",
            "P_emaildomain": "protonmail.com",
            "R_emaildomain": "protonmail.com",
            "C1": 15,
            "C2": 12,
            "D1": 1,
            "DeviceType": "mobile",
            "id_12": "NotFound",
            "id_15": "New",
        }
    )
    assert 0.0 <= res.fraud_probability <= 1.0
    assert res.risk_tier in {"LOW", "MEDIUM", "HIGH"}
    assert "not proof of fraud" in res.disclaimer.lower()
