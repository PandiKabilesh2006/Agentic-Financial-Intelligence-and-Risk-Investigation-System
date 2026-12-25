---
doc_id: doc_ieee_cis_guide
title: IEEE-CIS Fraud Detection Dataset Feature Guide
category: dataset_documentation
source_url: https://www.kaggle.com/competitions/ieee-fraud-detection
---

# IEEE-CIS Fraud Detection Dataset Feature Guide

## Scope & Target
The IEEE-CIS Fraud Detection dataset contains e-commerce payment transactions with binary label `isFraud` (`1` = fraudulent, `0` = legitimate). The competition `test_*` files lack labels and must not be used for supervised validation.

## Key Feature Groups
- **Transaction Core**: `TransactionID`, `TransactionDT` (timedelta in seconds from a reference point), `TransactionAmt` (payment amount in USD), `ProductCD` (product category code: `W`, `C`, `H`, `R`, `S`).
- **Card Attributes (`card1`–`card6`)**: Masked payment card identifiers, issuer/bank codes, card network (`card4`: visa, mastercard, etc.), and card type (`card6`: credit or debit).
- **Address & Distance (`addr1`, `addr2`, `dist1`)**: Masked billing region, country code, and distance between billing and shipping/IP locations.
- **Email Domains (`P_emaildomain`, `R_emaildomain`)**: Purchaser and recipient email domains.
- **Counting Features (`C1`–`C14`)**: Aggregated counts of how many addresses, cards, or entities are associated with the payment card.
- **Time Delta Features (`D1`–`D15`)**: Timedelta (in days) between transactions, such as days since previous transaction.
- **Match Features (`M1`–`M9`)**: Boolean/categorical match indicators (e.g., name on card vs. account).
- **Identity Features (`DeviceType`, `DeviceInfo`, `id_01`–`id_38`)**: Network, device, and browser signals available for a subset of transactions.

## Important Limitation
IEEE-CIS is completely independent of the Olist e-commerce dataset. Records must never be joined across the two datasets.
