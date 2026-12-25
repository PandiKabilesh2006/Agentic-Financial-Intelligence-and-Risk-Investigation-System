---
doc_id: doc_cnp_fraud
title: Card-Not-Present (CNP) Fraud and Velocity Patterns
category: transaction_fraud
source_url: https://www.federalreserve.gov/paymentsystems.htm
---

# Card-Not-Present (CNP) Fraud and Velocity Patterns

## Definition
Card-Not-Present (CNP) fraud occurs when stolen payment credentials are used in remote channels (e-commerce, mobile apps, MOTO) without a physical card or chip-and-PIN verification.

## Primary Detection Indicators
1. **Email & Identity Mismatches**: Mismatches between purchaser email domain (`P_emaildomain`) and recipient email domain (`R_emaildomain`), or sudden use of disposable/privacy-focused email providers.
2. **Velocity & Counting Anomalies**: Rapidly repeated attempts on the same card, address, or device within short intervals (captured in aggregated count features such as `C1`–`C14` in transaction datasets).
3. **Time-Delta Compression (`D` features)**: Very small time deltas (`D1`, `D3`) between consecutive transactions on the same card or account often indicate automated card-testing or BIN attacks.
4. **AVS and Verification Mismatches (`M` features)**: Discrepancies between billing address, shipping address, and cardholder name.
5. **Device & Browser Fingerprinting**: New or unseen device types (`id_15 = New`), missing identity attributes (`id_12 = NotFound`), or unusual `id_01` trust scores.

## Risk Mitigation Controls
- 3-D Secure (3DS2) step-up authentication for high-value or anomalous CNP transactions.
- Velocity rate limiting per card, IP, and device fingerprint.
- Machine learning risk scoring combining transaction amount, product code, card metadata, and historical velocity.
