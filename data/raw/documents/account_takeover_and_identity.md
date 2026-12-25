---
doc_id: doc_ato_identity
title: Account Takeover (ATO) and Identity Anomaly Signals
category: identity_risk
source_url: https://owasp.org/www-project-automated-threats-to-web-applications/
---

# Account Takeover (ATO) and Identity Anomaly Signals

## Overview
Account Takeover (ATO) occurs when an attacker gains unauthorized access to a legitimate customer or merchant account through phishing, credential stuffing, SIM swapping, or session hijacking.

## Behavioral & Technical Indicators
- **Unfamiliar Device or OS**: Login or checkout from a previously unseen `DeviceType` or `DeviceInfo`, often paired with anomalous browser strings (`id_31`).
- **Sudden Spending Shift**: Immediate high-value digital goods (`ProductCD = C` or `H`) purchases following a period of account dormancy.
- **Profile & Shipping Changes**: Rapid changes to shipping address (`addr1`), email domain, or payout bank details right before a large transaction.
- **High-Velocity Failed Logins**: Multiple failed authentication attempts followed by a successful session from a different geolocation (`dist1` spike).

## Merchant Account Compromise
When a **merchant** account is compromised, attackers may list high-demand electronics at steep discounts, collect instant payouts, and never ship goods—causing a sudden spike in `unavailable` or `canceled` orders and 1-star customer reviews.
