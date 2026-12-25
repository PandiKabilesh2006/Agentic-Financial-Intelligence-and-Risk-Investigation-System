---
doc_id: doc_payment_lifecycle
title: Payment Processing Lifecycle and Risk Reserves
category: payment_operations
source_url: https://stripe.com/docs/payments
---

# Payment Processing Lifecycle and Risk Reserves

## Stages of a Card Payment
1. **Authorization**: The merchant sends transaction details through the payment gateway and acquirer to the card network and issuing bank. The issuer checks funds/credit limit and fraud rules, returning an approval or decline.
2. **Capture / Clearing**: The merchant confirms fulfillment (e.g., shipment) and captures the authorized funds. Clearing exchanges transaction records between acquirer and issuer.
3. **Settlement**: Funds move from the issuer to the acquirer and are deposited into the merchant's payout account, minus interchange and processing fees.

## Installment Payments
In markets such as Brazil (represented in the Olist dataset), credit card purchases are frequently split into monthly installments (`payment_installments`). High installment counts on high-ticket items increase credit and dispute exposure over longer windows.

## Rolling Reserves
When a merchant exhibits elevated risk (high cancellation rate, rising disputes, or sudden volume spikes), payment processors may place a **rolling reserve**—holding back a percentage (e.g., 5%–15%) of gross processing volume for 90–180 days to cover potential chargebacks.
