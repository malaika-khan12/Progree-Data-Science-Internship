"""
Customer Segmentation with RFM, PCA and K-Means
Dataset : Online Retail II (UCI / Kaggle), place the file in this same folder
Outputs : elbow_curve.png, customer_segments.png, segment_profiles.png,
          customer_segments.csv, segment_summary.csv

Install : pip install pandas numpy scikit-learn matplotlib openpyxl
Run     : python customer_segmentation.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).resolve().parent
N_CLUSTERS = 4        # change this after looking at elbow_curve.png
MAX_K = 10            # largest cluster count to test in the elbow method
RANDOM_STATE = 42


# ---------- 1. LOAD ----------
def find_dataset():
    """Find the retail dataset (.xlsx or .csv) in this folder."""
    candidates = [
        p for p in FOLDER.iterdir()
        if p.suffix.lower() in (".xlsx", ".csv")
        and "retail" in p.name.lower()
    ]
    if not candidates:
        raise FileNotFoundError(
            "Could not find the dataset. Put the Online Retail II file "
            "(.xlsx or .csv) in the same folder as this script."
        )
    return candidates[0]


def load_data():
    path = find_dataset()
    print(f"Loading {path.name} (the Excel version can take a few minutes)...")
    if path.suffix.lower() == ".xlsx":
        sheets = pd.read_excel(path, sheet_name=None)  # the file has 2 sheets
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(path, encoding="latin-1")
    print(f"Loaded {len(df):,} rows")
    return df


def standardize_columns(df):
    """Different copies of the dataset name columns slightly differently."""
    mapping = {
        "invoice": "Invoice", "invoiceno": "Invoice",
        "quantity": "Quantity",
        "invoicedate": "InvoiceDate",
        "price": "Price", "unitprice": "Price",
        "customerid": "CustomerID",
    }
    renamed = {}
    for col in df.columns:
        key = str(col).replace(" ", "").replace("_", "").lower()
        if key in mapping:
            renamed[col] = mapping[key]
    return df.rename(columns=renamed)


# ---------- 2. CLEAN ----------
def clean_data(df):
    start = len(df)
    df = df.dropna(subset=["CustomerID"])                      # guest checkouts
    df = df[~df["Invoice"].astype(str).str.startswith("C")]    # cancellations
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]          # bad rows
    df = df.drop_duplicates()
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["TotalPrice"] = df["Quantity"] * df["Price"]
    print(f"Cleaning: {start:,} -> {len(df):,} rows, "
          f"{df['CustomerID'].nunique():,} unique customers")
    return df


# ---------- 3. RFM FEATURES ----------
def build_rfm(df):
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        Monetary=("TotalPrice", "sum"),
    )
    rfm["Recency"] = (snapshot - rfm["LastPurchase"]).dt.days
    rfm = rfm[["Recency", "Frequency", "Monetary"]]
    rfm = rfm[rfm["Monetary"] > 0]
    print(f"\nRFM table built for {len(rfm):,} customers")
    print(rfm.describe().round(1))
    return rfm


# ---------- 4. SCALE + PCA ----------
def scale_and_reduce(rfm):
    # log transform because spending is heavily skewed (a few huge buyers)
    rfm_log = np.log1p(rfm)
    scaled = StandardScaler().fit_transform(rfm_log)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(scaled)
    explained = pca.explained_variance_ratio_
    print(f"\nPCA: PC1 explains {explained[0]:.1%}, PC2 explains "
          f"{explained[1]:.1%} (total {explained.sum():.1%} of the variance)")
    return components


# ---------- 5. ELBOW METHOD ----------
def elbow_method(components):
    ks = list(range(1, MAX_K + 1))
    inertias, silhouettes = [], []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(components)
        inertias.append(model.inertia_)
        if k > 1:
            silhouettes.append(silhouette_score(components, labels))
    print("\nSilhouette score per k (higher is better):")
    for k, s in zip(ks[1:], silhouettes):
        print(f"  k={k}: {s:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(ks, inertias, marker="o")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (within-cluster spread)")
    axes[1].plot(ks[1:], silhouettes, marker="o", color="tab:green")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    plt.tight_layout()
    plt.savefig(FOLDER / "elbow_curve.png", dpi=150)


# ---------- 6. K-MEANS ----------
def fit_kmeans(components, rfm):
    model = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE)
    rfm = rfm.copy()
    rfm["Cluster"] = model.fit_predict(components)

    # scatter plot of segments
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(components[:, 0], components[:, 1],
                          c=rfm["Cluster"], cmap="viridis", s=12, alpha=0.7)
    plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
                c="red", marker="X", s=200, edgecolors="black", label="Centroids")
    plt.title(f"Customer Segments (K-Means, k={N_CLUSTERS})")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    plt.tight_layout()
    plt.savefig(FOLDER / "customer_segments.png", dpi=150)

    # what each segment looks like
    summary = rfm.groupby("Cluster").agg(
        Customers=("Recency", "size"),
        Avg_Recency_days=("Recency", "mean"),
        Avg_Frequency_orders=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
    ).round(1)
    summary["Share_%"] = (summary["Customers"] / summary["Customers"].sum() * 100).round(1)
    print("\nSegment summary:")
    print(summary.to_string())

    summary[["Avg_Recency_days", "Avg_Frequency_orders", "Avg_Monetary"]].plot(
        kind="bar", subplots=True, figsize=(9, 8), legend=False, rot=0,
        title=["Average recency (days, lower = more recent)",
               "Average number of orders",
               "Average total spend (£)"])
    plt.xlabel("Cluster")
    plt.tight_layout()
    plt.savefig(FOLDER / "segment_profiles.png", dpi=150)

    rfm.to_csv(FOLDER / "customer_segments.csv")
    summary.to_csv(FOLDER / "segment_summary.csv")


# ---------- RUN ----------
def main():
    df = standardize_columns(load_data())
    needed = {"Invoice", "Quantity", "InvoiceDate", "Price", "CustomerID"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}. "
                         f"Found: {list(df.columns)}")
    df = clean_data(df)
    rfm = build_rfm(df)
    components = scale_and_reduce(rfm)
    elbow_method(components)
    fit_kmeans(components, rfm)
    print("\nDone. Saved elbow_curve.png, customer_segments.png, "
          "segment_profiles.png, customer_segments.csv, segment_summary.csv")
    plt.show()


if __name__ == "__main__":
    main()