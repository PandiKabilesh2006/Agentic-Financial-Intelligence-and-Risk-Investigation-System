"""Dataset loaders for Olist e-commerce and IEEE-CIS fraud detection datasets.

Supports loading real Kaggle CSVs from data/raw/ when available, and provides
a clearly-labeled synthetic sample generator for local development/testing
when raw Kaggle files are not present.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)

OLIST_FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

IEEE_SELECTED_TX_COLS = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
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
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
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
]

IEEE_SELECTED_ID_COLS = [
    "TransactionID",
    "DeviceType",
    "DeviceInfo",
    "id_01",
    "id_02",
    "id_12",
    "id_15",
    "id_28",
    "id_29",
    "id_31",
]


def has_real_olist_data(raw_olist_dir: Path) -> bool:
    return all((raw_olist_dir / fname).exists() for fname in OLIST_FILES.values())


def has_real_ieee_data(raw_ieee_dir: Path) -> bool:
    return (raw_ieee_dir / "train_transaction.csv").exists()


def load_olist_tables(raw_olist_dir: Path) -> tuple[dict[str, pd.DataFrame], str]:
    """Load Olist CSV tables if present; otherwise generate synthetic sample data."""
    if has_real_olist_data(raw_olist_dir):
        logger.info("Loading real Olist CSV files from %s", raw_olist_dir)
        tables = {
            name: pd.read_csv(raw_olist_dir / fname)
            for name, fname in OLIST_FILES.items()
        }
        return tables, "public_olist_kaggle"

    logger.warning(
        "Real Olist CSVs not found in %s. Generating schema-faithful SYNTHETIC sample data.",
        raw_olist_dir,
    )
    return generate_synthetic_olist_tables(), "synthetic_olist_sample"


def load_ieee_cis_data(
    raw_ieee_dir: Path, max_rows: int | None = None
) -> tuple[pd.DataFrame, str]:
    """Load IEEE-CIS training data selectively to respect 16 GB RAM, or generate synthetic sample."""
    tx_path = raw_ieee_dir / "train_transaction.csv"
    id_path = raw_ieee_dir / "train_identity.csv"

    if tx_path.exists():
        logger.info("Loading real IEEE-CIS train_transaction.csv from %s", tx_path)
        tx_cols = pd.read_csv(tx_path, nrows=0).columns.tolist()
        use_tx = [c for c in IEEE_SELECTED_TX_COLS if c in tx_cols]
        tx_df = pd.read_csv(tx_path, usecols=use_tx, nrows=max_rows)
        if id_path.exists():
            id_cols = pd.read_csv(id_path, nrows=0).columns.tolist()
            use_id = [c for c in IEEE_SELECTED_ID_COLS if c in id_cols]
            id_df = pd.read_csv(id_path, usecols=use_id)
            merged = tx_df.merge(id_df, on="TransactionID", how="left")
        else:
            merged = tx_df
        return merged, "public_ieee_cis_kaggle"

    logger.warning(
        "Real IEEE-CIS CSVs not found in %s. Generating schema-faithful SYNTHETIC sample data.",
        raw_ieee_dir,
    )
    return generate_synthetic_ieee_data(), "synthetic_ieee_cis_sample"


def generate_synthetic_olist_tables(seed: int = 42) -> dict[str, pd.DataFrame]:
    """Generate a deterministic, schema-faithful synthetic Olist dataset for dev/testing."""
    rng = np.random.default_rng(seed)

    categories = [
        ("eletronicos", "electronics"),
        ("informatica_acessorios", "computers_accessories"),
        ("beleza_saude", "health_beauty"),
        ("moveis_decoracao", "furniture_decor"),
        ("relogios_presentes", "watches_gifts"),
        ("esporte_lazer", "sports_leisure"),
    ]
    cat_df = pd.DataFrame(
        categories, columns=["product_category_name", "product_category_name_english"]
    )

    states = ["SP", "RJ", "MG", "RS", "PR", "BA"]
    cities = {
        "SP": "sao paulo",
        "RJ": "rio de janeiro",
        "MG": "belo horizonte",
        "RS": "porto alegre",
        "PR": "curitiba",
        "BA": "salvador",
    }

    n_sellers = 25
    sellers_rows: list[dict[str, Any]] = []
    for i in range(1, n_sellers + 1):
        st = states[i % len(states)]
        sellers_rows.append(
            {
                "seller_id": f"seller_{i:03d}",
                "seller_zip_code_prefix": int(1000 + i * 37),
                "seller_city": cities[st],
                "seller_state": st,
            }
        )
    sellers_df = pd.DataFrame(sellers_rows)

    n_customers = 180
    cust_rows: list[dict[str, Any]] = []
    for i in range(1, n_customers + 1):
        st = states[int(rng.integers(0, len(states)))]
        cust_rows.append(
            {
                "customer_id": f"cust_{i:04d}",
                "customer_unique_id": f"uniq_cust_{(i % 140) + 1:04d}",
                "customer_zip_code_prefix": int(2000 + (i % 90) * 19),
                "customer_city": cities[st],
                "customer_state": st,
            }
        )
    customers_df = pd.DataFrame(cust_rows)

    n_products = 60
    prod_rows: list[dict[str, Any]] = []
    for i in range(1, n_products + 1):
        cat_pt = categories[i % len(categories)][0]
        prod_rows.append(
            {
                "product_id": f"prod_{i:04d}",
                "product_category_name": cat_pt,
                "product_name_lenght": int(rng.integers(25, 65)),
                "product_description_lenght": int(rng.integers(150, 900)),
                "product_photos_qty": int(rng.integers(1, 6)),
                "product_weight_g": int(rng.integers(200, 5000)),
            }
        )
    products_df = pd.DataFrame(prod_rows)

    # Create 650 orders across 2025-01 to 2025-06.
    # Make seller_007 and seller_013 exhibit recent risk spikes (late deliveries, low reviews, high-value canceled/flagged patterns)
    base_date = datetime(2025, 1, 1)
    n_orders = 650
    orders_rows: list[dict[str, Any]] = []
    items_rows: list[dict[str, Any]] = []
    payments_rows: list[dict[str, Any]] = []
    reviews_rows: list[dict[str, Any]] = []

    payment_types = ["credit_card", "boleto", "voucher", "debit_card"]

    for i in range(1, n_orders + 1):
        order_id = f"ord_{i:05d}"
        cust_id = f"cust_{int(rng.integers(1, n_customers + 1)):04d}"
        day_offset = int(rng.integers(0, 180))
        purchase_ts = base_date + timedelta(days=day_offset, hours=int(rng.integers(0, 24)))

        # Concentrate seller_007 and seller_013 in recent months (day_offset >= 120)
        if i % 11 == 0 and day_offset >= 110:
            seller_id = "seller_007"
            risky = True
        elif i % 17 == 0 and day_offset >= 120:
            seller_id = "seller_013"
            risky = True
        else:
            seller_id = f"seller_{int(rng.integers(1, n_sellers + 1)):03d}"
            risky = seller_id in {"seller_007", "seller_013"} and day_offset >= 115

        if risky and rng.random() < 0.42:
            status = str(rng.choice(["canceled", "unavailable", "shipped"]))
            delivered_ts = None
            review_score = int(rng.choice([1, 1, 2]))
            review_msg = "Order delayed or never arrived; suspicious payment verification issue."
        else:
            status = "delivered" if rng.random() < 0.94 else "canceled"
            delivered_ts = (
                (purchase_ts + timedelta(days=int(rng.integers(2, 12)))).strftime("%Y-%m-%d %H:%M:%S")
                if status == "delivered"
                else None
            )
            review_score = int(rng.choice([4, 5, 5, 5, 3])) if status == "delivered" else 1
            review_msg = (
                "Fast delivery and good product quality."
                if review_score >= 4
                else "Delivery issue with order."
            )

        est_ts = (purchase_ts + timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
        orders_rows.append(
            {
                "order_id": order_id,
                "customer_id": cust_id,
                "order_status": status,
                "order_purchase_timestamp": purchase_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "order_approved_at": (purchase_ts + timedelta(minutes=25)).strftime("%Y-%m-%d %H:%M:%S"),
                "order_delivered_customer_date": delivered_ts,
                "order_estimated_delivery_date": est_ts,
            }
        )

        n_items = 2 if (risky and rng.random() < 0.5) else 1
        order_total = 0.0
        for item_seq in range(1, n_items + 1):
            prod_id = f"prod_{int(rng.integers(1, n_products + 1)):04d}"
            price = float(np.round(rng.uniform(350, 1400) if risky else rng.uniform(35, 420), 2))
            freight = float(np.round(rng.uniform(12, 48), 2))
            order_total += price + freight
            items_rows.append(
                {
                    "order_id": order_id,
                    "order_item_id": item_seq,
                    "product_id": prod_id,
                    "seller_id": seller_id,
                    "price": price,
                    "freight_value": freight,
                }
            )

        ptype = "credit_card" if risky else str(rng.choice(payment_types, p=[0.74, 0.18, 0.05, 0.03]))
        installments = int(rng.integers(6, 12)) if (risky and ptype == "credit_card") else int(rng.integers(1, 6))
        payments_rows.append(
            {
                "order_id": order_id,
                "payment_sequential": 1,
                "payment_type": ptype,
                "payment_installments": installments,
                "payment_value": round(order_total, 2),
            }
        )

        reviews_rows.append(
            {
                "review_id": f"rev_{i:05d}",
                "order_id": order_id,
                "review_score": review_score,
                "review_comment_title": "Order feedback",
                "review_comment_message": review_msg,
                "review_creation_date": (purchase_ts + timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

    return {
        "customers": customers_df,
        "orders": pd.DataFrame(orders_rows),
        "order_items": pd.DataFrame(items_rows),
        "order_payments": pd.DataFrame(payments_rows),
        "order_reviews": pd.DataFrame(reviews_rows),
        "products": products_df,
        "sellers": sellers_df,
        "category_translation": cat_df,
    }


def generate_synthetic_ieee_data(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate a schema-faithful synthetic IEEE-CIS transaction sample (~3.5% fraud rate)."""
    rng = np.random.default_rng(seed)
    fraud_prob = 0.035
    is_fraud = rng.binomial(1, fraud_prob, size=n_rows)

    tx_amt = np.where(
        is_fraud == 1,
        rng.lognormal(mean=5.4, sigma=0.8, size=n_rows),
        rng.lognormal(mean=4.2, sigma=0.75, size=n_rows),
    )
    tx_amt = np.round(np.clip(tx_amt, 5.0, 5000.0), 2)

    product_cd = np.where(
        is_fraud == 1,
        rng.choice(["W", "C", "H", "R", "S"], size=n_rows, p=[0.25, 0.45, 0.15, 0.10, 0.05]),
        rng.choice(["W", "C", "H", "R", "S"], size=n_rows, p=[0.70, 0.12, 0.08, 0.06, 0.04]),
    )
    card4 = rng.choice(["visa", "mastercard", "discover", "american express"], size=n_rows, p=[0.62, 0.30, 0.04, 0.04])
    card6 = np.where(
        is_fraud == 1,
        rng.choice(["credit", "debit"], size=n_rows, p=[0.72, 0.28]),
        rng.choice(["credit", "debit"], size=n_rows, p=[0.28, 0.72]),
    )
    p_email = np.where(
        is_fraud == 1,
        rng.choice(["gmail.com", "protonmail.com", "yahoo.com", "outlook.com"], size=n_rows, p=[0.45, 0.25, 0.15, 0.15]),
        rng.choice(["gmail.com", "yahoo.com", "outlook.com", "hotmail.com"], size=n_rows, p=[0.50, 0.20, 0.15, 0.15]),
    )
    r_email = np.where(is_fraud == 1, p_email, rng.choice(["gmail.com", "none", "yahoo.com"], size=n_rows))

    c1 = np.where(is_fraud == 1, rng.integers(3, 25, size=n_rows), rng.integers(1, 5, size=n_rows))
    c2 = np.where(is_fraud == 1, rng.integers(2, 20, size=n_rows), rng.integers(1, 4, size=n_rows))
    d1 = np.where(is_fraud == 1, rng.integers(0, 15, size=n_rows), rng.integers(10, 365, size=n_rows))

    df = pd.DataFrame(
        {
            "TransactionID": np.arange(2987000, 2987000 + n_rows),
            "isFraud": is_fraud,
            "TransactionDT": np.sort(rng.integers(86400, 15811200, size=n_rows)),
            "TransactionAmt": tx_amt,
            "ProductCD": product_cd,
            "card1": rng.integers(1000, 18000, size=n_rows),
            "card2": rng.choice([111.0, 321.0, 490.0, 555.0], size=n_rows),
            "card3": 150.0,
            "card4": card4,
            "card5": rng.choice([102.0, 166.0, 224.0, 226.0], size=n_rows),
            "card6": card6,
            "addr1": rng.integers(100, 500, size=n_rows),
            "addr2": 87.0,
            "dist1": np.round(rng.exponential(scale=45.0, size=n_rows), 1),
            "P_emaildomain": p_email,
            "R_emaildomain": r_email,
            "C1": c1,
            "C2": c2,
            "C3": 0,
            "C4": np.where(is_fraud == 1, rng.integers(1, 6, size=n_rows), 0),
            "C5": rng.integers(0, 3, size=n_rows),
            "D1": d1,
            "D2": d1,
            "D3": np.where(is_fraud == 1, rng.integers(0, 5, size=n_rows), rng.integers(5, 60, size=n_rows)),
            "M1": rng.choice(["T", "F"], size=n_rows, p=[0.85, 0.15]),
            "M2": rng.choice(["T", "F"], size=n_rows, p=[0.80, 0.20]),
            "M3": rng.choice(["T", "F"], size=n_rows, p=[0.75, 0.25]),
            "M4": np.where(is_fraud == 1, rng.choice(["M2", "M1", "M0"], size=n_rows), rng.choice(["M0", "M1", "M2"], size=n_rows)),
            "M5": rng.choice(["T", "F"], size=n_rows),
            "M6": rng.choice(["T", "F"], size=n_rows),
            "DeviceType": np.where(is_fraud == 1, rng.choice(["mobile", "desktop"], size=n_rows, p=[0.65, 0.35]), rng.choice(["desktop", "mobile"], size=n_rows, p=[0.60, 0.40])),
            "DeviceInfo": np.where(is_fraud == 1, "Android_Unknown", "Windows"),
            "id_01": np.where(is_fraud == 1, rng.uniform(-45, -5, size=n_rows), rng.uniform(-10, 0, size=n_rows)).round(1),
            "id_02": rng.integers(10000, 300000, size=n_rows),
            "id_12": np.where(is_fraud == 1, "NotFound", "Found"),
            "id_15": np.where(is_fraud == 1, "New", "Found"),
            "id_28": rng.choice(["Found", "New"], size=n_rows),
            "id_29": rng.choice(["Found", "NotFound"], size=n_rows),
            "id_31": rng.choice(["chrome 70.0", "safari", "firefox", "samsung browser"], size=n_rows),
        }
    )
    return df
