---
doc_id: doc_olist_schema_guide
title: Olist Brazilian E-Commerce Schema and Analytics Guide
category: dataset_documentation
source_url: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
---

# Olist Brazilian E-Commerce Schema and Analytics Guide

## Overview
The Olist dataset models an online marketplace in Brazil across customers, orders, sellers, products, payments, and reviews.

## Core Tables and Relationships
- `customers` (`customer_id`, `customer_unique_id`, `customer_zip_code_prefix`, `customer_city`, `customer_state`)
- `orders` (`order_id`, `customer_id`, `order_status`, `order_purchase_timestamp`, `order_approved_at`, `order_delivered_customer_date`, `order_estimated_delivery_date`)
- `order_items` (`order_id`, `order_item_id`, `product_id`, `seller_id`, `price`, `freight_value`)
- `order_payments` (`order_id`, `payment_sequential`, `payment_type`, `payment_installments`, `payment_value`)
- `order_reviews` (`review_id`, `order_id`, `review_score`, `review_comment_title`, `review_comment_message`, `review_creation_date`)
- `products` (`product_id`, `product_category_name`, `product_weight_g`, ...)
- `sellers` (`seller_id`, `seller_zip_code_prefix`, `seller_city`, `seller_state`)
- `category_translation` (`product_category_name`, `product_category_name_english`)

## Important Limitation
Olist does not contain explicit `isFraud` labels. Risk investigations on Olist sellers rely on proxy behavioral indicators such as cancellation rates, unfulfilled deliveries, low review scores, negative review comments, and payment installment/value anomalies.
