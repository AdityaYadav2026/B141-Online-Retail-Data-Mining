from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

def build_rfm(customer_sales: pd.DataFrame, output_dir: str):
    """Build RFM features and evaluate K-Means values from 2 to 6 clusters."""
    data = customer_sales.copy()
    reference_date = data["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = data.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("LineRevenue", "sum")
    ).reset_index()

    # RFM values should be positive for log transformation.
    rfm = rfm[(rfm["Frequency"] > 0) & (rfm["Monetary"] > 0)].copy()
    rfm["Recency_log"] = np.log1p(rfm["Recency"])
    rfm["Frequency_log"] = np.log1p(rfm["Frequency"])
    rfm["Monetary_log"] = np.log1p(rfm["Monetary"])

    features = ["Recency_log", "Frequency_log", "Monetary_log"]
    scaler = StandardScaler()
    X = scaler.fit_transform(rfm[features])

    rows = []
    models = {}
    max_k = min(6, len(rfm) - 1)
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        score = silhouette_score(X, labels)
        dbi = davies_bouldin_score(X, labels)
        rows.append({
            "k": k,
            "silhouette_score": score,
            "davies_bouldin_score": dbi,
            "inertia": model.inertia_
        })
        models[k] = (model, labels)

    metrics = pd.DataFrame(rows)
    if metrics.empty:
        raise ValueError("Not enough customers to evaluate K-Means clustering.")

    best_k = int(metrics.loc[metrics["silhouette_score"].idxmax(), "k"])
    best_model, best_labels = models[best_k]
    rfm["Cluster"] = best_labels

    profiles = rfm.groupby("Cluster").agg(
        Customers=("CustomerID", "count"),
        AverageRecencyDays=("Recency", "mean"),
        AverageInvoiceFrequency=("Frequency", "mean"),
        AverageMonetaryValue=("Monetary", "mean"),
        TotalMonetaryValue=("Monetary", "sum")
    ).reset_index()

    out = Path(output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rfm.to_csv(out / "tables/customer_rfm_segments.csv", index=False)
    metrics.to_csv(out / "tables/kmeans_evaluation.csv", index=False)
    profiles.to_csv(out / "tables/cluster_profiles.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(metrics["k"], metrics["silhouette_score"], marker="o")
    plt.title("K-Means Silhouette Score by Number of Clusters")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.xticks(metrics["k"])
    plt.tight_layout()
    plt.savefig(out / "figures/kmeans_silhouette_scores.png", dpi=160)
    plt.close()

    return rfm, metrics, profiles, best_k
