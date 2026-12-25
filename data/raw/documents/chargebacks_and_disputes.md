---
doc_id: doc_chargebacks
title: Chargebacks, Disputes, and Friendly Fraud
category: payment_disputes
source_url: https://www.pcisecuritystandards.org/
---

# Chargebacks, Disputes, and Friendly Fraud

## Overview
A chargeback is a forced payment reversal initiated by a cardholder through their issuing bank rather than requesting a refund directly from the merchant. Chargebacks protect consumers from unauthorized transactions, undelivered goods, and billing errors, but elevated chargeback rates expose merchants to financial losses, acquirer penalties, and card network monitoring programs.

## Common Chargeback Reason Categories
1. **Fraud / Unauthorized Transaction**: The cardholder claims they did not authorize or participate in the transaction. Often associated with Card-Not-Present (CNP) purchases, stolen credentials, or account takeover.
2. **Item Not Received (INR)**: The buyer states that purchased goods or services were never delivered within the promised timeframe. High INR rates often correlate with merchant fulfillment breakdowns, shipping delays, or exit scams.
3. **Significantly Not as Described (SNAD)**: The product or service differed materially from the merchant's description or was defective.
4. **Processing / Duplicate Billing Errors**: Multiple charges for a single order, incorrect amounts, or failed credit issuance.

## Friendly Fraud (First-Party Misuse)
Friendly fraud occurs when a legitimate cardholder completes a purchase and later disputes the charge as unauthorized or undelivered to obtain a free item or bypass a merchant's return policy. Evidence such as signed delivery confirmation, IP/device consistency, prior order history, and customer communication logs are used during representment to contest friendly fraud.

## Risk Thresholds and Monitoring
Card networks typically flag merchants when monthly chargeback-to-transaction ratios exceed **0.9% to 1.0%** alongside a minimum absolute dispute count (for example, 100 disputes per month). Early warning thresholds often trigger around **0.65%**.
