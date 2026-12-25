---
doc_id: doc_merchant_risk
title: Merchant Risk Monitoring and Suspicious Pattern Indicators
category: merchant_risk
source_url: https://www.fatf-gafi.org/
---

# Merchant Risk Monitoring and Suspicious Pattern Indicators

## Why Merchant Risk Increases
A merchant's risk profile can escalate abruptly due to operational failures, account compromise, bust-out schemes, or collusion with fraudulent buyers. Risk investigations combine transaction velocity, order fulfillment metrics, payment behavior, and customer sentiment.

## Key Merchant Risk Signals
1. **Sudden Spike in Canceled or Unavailable Orders**: A sharp increase in `canceled` or `unavailable` order statuses—especially when paired with unfulfilled delivery timestamps—indicates potential inventory failure, fulfillment collapse, or deliberate non-delivery fraud.
2. **Surge in High-Value Orders & Installments**: Fraudsters or colluding merchants frequently shift from low-ticket items to high-value electronics or luxury goods using maximum installment plans (`payment_installments >= 6`) to maximize payout before chargebacks arrive.
3. **Customer Review Deterioration**: A sudden drop in average review scores (e.g., 1-star or 2-star reviews) mentioning non-delivery, counterfeit goods, or payment verification issues is an early leading indicator of future chargebacks.
4. **Transaction Velocity Anomaly**: A sudden 2x-5x surge in daily order volume compared to the merchant's 30-day or 90-day baseline, particularly concentrated in a single product category or geographic corridor.
5. **High Refund or Dispute Concentration**: When a disproportionate share of a merchant's revenue comes from disputed or unapproved transactions.

## Investigation Best Practices
Analysts should compare a merchant's **recent window** (e.g., last 30–60 days) against their **historical baseline** across:
- Order cancellation rate (`canceled / total_orders`)
- Average order value (AOV) and payment installment distribution
- Average review score and negative review text themes
- Delivery completion rate and average delivery delay
