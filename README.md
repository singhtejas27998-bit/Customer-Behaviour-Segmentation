Goal: group customers by purchasing behaviour (value + activity) so marketing/product teams can run targeted campaigns (winback, VIP rewards, cross-sell).

Key concepts:

RFM:

Recency = days since last purchase (lower is better).

Frequency = number of purchases (higher is better).

Monetary = total spend (higher is better).

Segmentation approaches:

Score-based RFM (quantiles → segment names like “Champions”, “At Risk”).

Unsupervised clustering (K-Means) on RFM features to discover patterns.

Churn prediction: supervised model to predict customers likely to churn (so you can take action).

LTV (Customer Lifetime Value): can be estimated using probabilistic models (BG/NBD + Gamma-Gamma) or simpler heuristics — not fully implemented here due to scope, but I’ll note how to extend.
