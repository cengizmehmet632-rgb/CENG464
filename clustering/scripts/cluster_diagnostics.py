
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans

ROOT = Path.home() / "Desktop" / "CENG464_Project"
sys.path.insert(0, str(ROOT / "clustering" / "scripts"))

from preprocess import load_inputs, build_preprocessor, cv_splits

warnings.filterwarnings("ignore")

# Load data
X, y, folds, ftypes = load_inputs(
    data_dir=str(ROOT / "data"),
    drop_identical_duplicates=True,
    meta_dir=str(ROOT / "data")
)

# First fold, training data only
train_idx, test_idx = next(cv_splits(folds))[1]
X_train = X.iloc[train_idx].reset_index(drop=True)

# Reproduce the pilot clustering
prep = build_preprocessor(ftypes, encoding="onehot", scale=True)
Z = prep.fit_transform(X_train)
A = Z.to_numpy(dtype=np.float32)

model = KMeans(n_clusters=2, n_init=10, random_state=42)
labels = model.fit_predict(A)

# Read the previous top-20 feature list
association_file = (
    ROOT / "clustering" / "results" /
    "cluster_profiles" / "feature_associations.csv"
)

top_features = pd.read_csv(association_file)["feature"].head(20).tolist()

summary_rows = []
distribution_rows = []

for feature in top_features:
    if feature not in X_train.columns:
        continue

    values = X_train[feature].fillna("__MISSING__").astype(str)
    table = pd.crosstab(values, labels)

    # Ensure both clusters are represented
    for cluster in [0, 1]:
        if cluster not in table.columns:
            table[cluster] = 0

    table = table[[0, 1]]
    table = table.sort_index()

    n = int(table.to_numpy().sum())
    n_categories = len(table)

    if n_categories < 2:
        continue

    chi2 = chi2_contingency(table, correction=False)[0]
    phi2 = chi2 / n

    r, k = table.shape

    # Ordinary Cramer's V
    denominator = min(r - 1, k - 1)
    raw_v = np.sqrt(phi2 / denominator) if denominator > 0 else 0

    # Bias-corrected Cramer's V
    phi2_corrected = max(
        0,
        phi2 - ((k - 1) * (r - 1)) / (n - 1)
    )

    r_corrected = r - ((r - 1) ** 2) / (n - 1)
    k_corrected = k - ((k - 1) ** 2) / (n - 1)

    corrected_denominator = min(
        r_corrected - 1,
        k_corrected - 1
    )

    corrected_v = (
        np.sqrt(phi2_corrected / corrected_denominator)
        if corrected_denominator > 0 else 0
    )

    summary_rows.append({
        "feature": feature,
        "categories": n_categories,
        "smallest_category_count": int(table.sum(axis=1).min()),
        "largest_category_count": int(table.sum(axis=1).max()),
        "raw_cramers_v": raw_v,
        "corrected_cramers_v": corrected_v
    })

    for category, row in table.iterrows():
        total = int(row.sum())

        distribution_rows.append({
            "feature": feature,
            "category": category,
            "total": total,
            "cluster_0_count": int(row[0]),
            "cluster_1_count": int(row[1]),
            "cluster_0_pct": row[0] / total if total else 0,
            "cluster_1_pct": row[1] / total if total else 0
        })

# Save results
out_dir = ROOT / "clustering" / "results" / "cluster_profiles"
out_dir.mkdir(parents=True, exist_ok=True)

summary = pd.DataFrame(summary_rows).sort_values(
    "corrected_cramers_v", ascending=False
)

distributions = pd.DataFrame(distribution_rows)

summary_path = out_dir / "association_diagnostics.csv"
distribution_path = out_dir / "category_distributions.csv"

summary.to_csv(summary_path, index=False)
distributions.to_csv(distribution_path, index=False)

print("\nCLUSTER DIAGNOSTICS")
print(summary.to_string(index=False))

print("\nCATEGORY DISTRIBUTIONS (FIRST 40 ROWS)")
print(distributions.head(40).to_string(index=False))

print("\nSAVED:")
print(summary_path)
print(distribution_path)

print("\nDIAGNOSTICS COMPLETE")
