# Customer Behaviour & Segmentation — runnable notebook
# Requirements: pandas, numpy, matplotlib, seaborn, scikit-learn
# Install if needed: pip install pandas numpy matplotlib seaborn scikit-learn

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
# ------ synthetic dataset generation ------
np.random.seed(42)

n_customers = 2000
customer_ids = [f"C{100000 + i}" for i in range(n_customers)]

# simulate number of purchases per customer (zipf-like)
purchase_counts = np.random.zipf(a=1.8, size=n_customers)
purchase_counts = np.clip(purchase_counts, 1, 30)  # limit extremes

rows = []
today = datetime(2025, 11, 13)  # use fixed date for reproducibility

for cid, cnt in zip(customer_ids, purchase_counts):
    # simulate purchasing dates across last 365 days (more recent bias)
    for _ in range(cnt):
        days_ago = int(np.random.exponential(scale=90))  # exponential -> more recent purchases common
        days_ago = np.clip(days_ago, 0, 365)
        order_date = today - timedelta(days=int(days_ago))
        # simulate order value (skewed)
        order_value = np.round(np.random.gamma(shape=2.0, scale=50.0), 2)  # typical order value
        rows.append([cid, order_date, order_value])

tx = pd.DataFrame(rows, columns=["customer_id", "order_date", "order_value"])
tx['order_date'] = pd.to_datetime(tx['order_date'])
tx = tx.sort_values(['customer_id', 'order_date']).reset_index(drop=True)
print("Transactions shape:", tx.shape)
tx.head()
# ------ RFM calculation ------
snapshot_date = today + timedelta(days=1)  # "analysis date" (one day after last data point)
rfm = tx.groupby('customer_id').agg({
    'order_date': lambda x: (snapshot_date - x.max()).days,  # Recency in days
    'customer_id': 'count',                                 # Frequency
    'order_value': 'sum'                                    # Monetary
}).rename(columns={'order_date': 'recency', 'customer_id': 'frequency', 'order_value': 'monetary'})

rfm = rfm.reset_index()
# Clean monetary (remove zeros if any)
rfm['monetary'] = rfm['monetary'].clip(lower=0.01)
rfm.describe().round(2)
# ------ quick EDA ------
fig, axes = plt.subplots(1, 3, figsize=(18,4))
sns.histplot(rfm['recency'], bins=40, ax=axes[0])
axes[0].set_title('Recency (days)')
sns.histplot(rfm['frequency'], bins=40, ax=axes[1])
axes[1].set_title('Frequency (orders)')
sns.histplot(rfm['monetary'], bins=40, ax=axes[2])
axes[2].set_title('Monetary (total spend)')
plt.show()

# Scatter frequency vs monetary (log scale for clarity)
plt.figure(figsize=(8,6))
plt.scatter(rfm['frequency'], rfm['monetary'], alpha=0.6)
plt.xscale('symlog')
plt.yscale('symlog')
plt.xlabel('Frequency')
plt.ylabel('Monetary')
plt.title('Frequency vs Monetary (symlog)')
plt.show()
# ------ RFM scoring using quintiles (1-5) ------
# For recency lower is better -> we invert the score
rfm['R_score'] = pd.qcut(rfm['recency'], 5, labels=[5,4,3,2,1]).astype(int)
rfm['F_score'] = pd.qcut(rfm['frequency'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)
rfm['M_score'] = pd.qcut(rfm['monetary'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)

rfm['RFM_score'] = rfm['R_score'].map(str) + rfm['F_score'].map(str) + rfm['M_score'].map(str)
# numeric combined score (for ranking)
rfm['RFM_sum'] = rfm[['R_score','F_score','M_score']].sum(axis=1)

# simple mapping to segment based on RFM_sum
def label_segment(x):
    if x >= 13:
        return 'Champions'
    if x >= 10:
        return 'Loyal Customers'
    if x >= 8:
        return 'Potential Loyalist'
    if x >= 6:
        return 'At Risk'
    return 'Need Attention'

rfm['segment'] = rfm['RFM_sum'].apply(label_segment)

rfm[['customer_id','recency','frequency','monetary','R_score','F_score','M_score','RFM_sum','segment']].head(10)
# ------ KMeans clustering ------
features = rfm[['recency','frequency','monetary']].copy()
# log transform to reduce skew, then scale
features['recency_log'] = np.log1p(features['recency'])
features['frequency_log'] = np.log1p(features['frequency'])
features['monetary_log'] = np.log1p(features['monetary'])

X = features[['recency_log','frequency_log','monetary_log']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# choose k=4 for demo
k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
rfm['kmeans_cluster'] = kmeans.fit_predict(X_scaled)

# examine cluster centers in original scale (approx)
centers = scaler.inverse_transform(kmeans.cluster_centers_)
centers_df = pd.DataFrame(np.expm1(centers), columns=['recency','frequency','monetary'])
print("Cluster centers (approx original scale):")
print(centers_df.round(2))

# cluster sizes
print("\nCluster sizes:")
print(rfm['kmeans_cluster'].value_counts().sort_index())
# ------ 2D scatter projection using first two PCA components for visualization ------
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=42)
proj = pca.fit_transform(X_scaled)
plt.figure(figsize=(8,6))
for c in sorted(rfm['kmeans_cluster'].unique()):
    mask = rfm['kmeans_cluster'] == c
    plt.scatter(proj[mask,0], proj[mask,1], alpha=0.6, label=f'Cluster {c}')
plt.legend()
plt.title('KMeans clusters (PCA projection)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.show()
# ------ churn labeling ------
churn_threshold = 90  # days without purchase -> churn
rfm['churn_label'] = (rfm['recency'] > churn_threshold).astype(int)  # 1 = churned, 0 = active

# features for churn model
model_features = rfm[['recency','frequency','monetary','R_score','F_score','M_score']]
# log transform monetary and frequency helps
model_features['monetary_log'] = np.log1p(model_features['monetary'])
model_features['frequency_log'] = np.log1p(model_features['frequency'])
X = model_features[['recency','frequency_log','monetary_log','R_score','F_score','M_score']].values
y = rfm['churn_label'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

clf = LogisticRegression(max_iter=200)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:,1]

print("Churn classification report:")
print(classification_report(y_test, y_pred, digits=4))
print("ROC AUC:", round(roc_auc_score(y_test, y_proba), 4))
# Export 'winback' segment customers
winback = rfm[(rfm['segment'].isin(['At Risk','Need Attention'])) & (rfm['churn_label'] == 1)]
print("Winback targets:", winback.shape[0])
# winback[['customer_id','recency','frequency','monetary','segment']].to_csv('winback_targets.csv', index=False)
