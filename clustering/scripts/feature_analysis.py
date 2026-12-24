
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

train_idx, test_idx = next(cv_splits(folds))[1]
X_train = X.iloc[train_idx].reset_index(drop=True)

# Preprocess predictors only; target is NOT used
prep = build_preprocessor(ftypes, encoding="onehot", scale=True)
Z = prep.fit_transform(X_train)
A = Z.to_numpy(dtype=np.float32)

# KMeans clustering
model = KMeans(n_clusters=2, n_init=10, random_state=42)
labels = model.fit_predict(A)

# Association scores
results = []

for col in X_train.columns:
    series = X_train[col]

    if col in ftypes["numeric"]:
        values = pd.to_numeric(series, errors="coerce")
        valid = values.notna()

        if valid.sum() < 10 or values[valid].nunique() < 2:
            continue

        vals = values[valid].to_numpy(dtype=float)
        groups = labels[valid.to_numpy()]

        overall_mean = vals.mean()
        total_ss = np.sum((vals - overall_mean) ** 2)

        if total_ss == 0:
            continue

        between_ss = 0.0
        for group in np.unique(groups):
            group_vals = vals[groups == group]
            between_ss += len(group_vals) * (
                group_vals.mean() - overall_mean
            ) ** 2

        score = between_ss / total_ss
        method = "Eta-squared"

    else:
        data = series.fillna("__MISSING__").astype(str)
        table = pd.crosstab(data, labels)

        if min(table.shape) < 2:
            continue

        chi2 = chi2_contingency(table, correction=False)[0]
        n = table.to_numpy().sum()
        denom = n * min(table.shape[0] - 1, table.shape[1] - 1)

        if denom == 0:
            continue

        score = np.sqrt(chi2 / denom)
        method = "Cramers_V"

    results.append({
        "feature": col,
        "type": method,
        "score": score
    })

result = pd.DataFrame(results)
result = result.sort_values("score", ascending=False)

# Save all feature scores
out_dir = ROOT / "clustering" / "results" / "cluster_profiles"
out_dir.mkdir(parents=True, exist_ok=True)

result.to_csv(out_dir / "feature_associations.csv", index=False)

print("\nTOP 20 FEATURES")
print(result.head(20).to_string(index=False))

# Numeric feature means by cluster
numeric_rows = []

for col in ftypes["numeric"]:
    values = pd.to_numeric(X_train[col], errors="coerce")

    for group in np.unique(labels):
        subset = values[labels == group]
        numeric_rows.append({
            "feature": col,
            "cluster": int(group),
            "mean": subset.mean(),
            "median": subset.median()
        })

pd.DataFrame(numeric_rows).to_csv(
    out_dir / "numeric_cluster_profiles.csv",
    index=False
)

print("\nSAVED:")
print(out_dir / "feature_associations.csv")
print(out_dir / "numeric_cluster_profiles.csv")
print("\nFEATURE ANALYSIS COMPLETE")
