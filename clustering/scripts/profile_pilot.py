
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

ROOT = Path.home() / "Desktop" / "CENG464_Project"
sys.path.insert(0, str(ROOT / "clustering" / "scripts"))

from preprocess import load_inputs, build_preprocessor, cv_splits

warnings.filterwarnings("ignore")

# 1. Load data
X, y, folds, ftypes = load_inputs(
    data_dir=str(ROOT / "data"),
    drop_identical_duplicates=True,
    meta_dir=str(ROOT / "data")
)

# 2. First fold training data
train_idx, test_idx = next(cv_splits(folds))[1]

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx].to_numpy()

# 3. Preprocess WITHOUT target variable
preprocessor = build_preprocessor(
    ftypes,
    encoding="onehot",
    scale=True
)

Z = preprocessor.fit_transform(X_train)
A = Z.to_numpy(dtype=np.float32)

# 4. Fit clustering algorithms
models = {
    "KMeans": KMeans(
        n_clusters=2,
        n_init=10,
        random_state=42
    ),
    "GMM": GaussianMixture(
        n_components=2,
        covariance_type="diag",
        n_init=3,
        random_state=42,
        reg_covar=1e-5
    )
}

labels = {}

for name, model in models.items():
    labels[name] = model.fit_predict(A)

# 5. Cluster profiles
profile_rows = []

for name, cluster_labels in labels.items():
    df = pd.DataFrame({
        "cluster": cluster_labels,
        "flourishing": y_train
    })

    summary = df.groupby("cluster").agg(
        size=("flourishing", "size"),
        flourishing_rate=("flourishing", "mean")
    ).reset_index()

    summary.insert(0, "algorithm", name)
    profile_rows.append(summary)

    print("\n", name)
    print(summary.to_string(index=False))

# 6. Compare assignments
ari = adjusted_rand_score(
    labels["KMeans"],
    labels["GMM"]
)

print("\nKMeans vs GMM Adjusted Rand Index:", round(ari, 4))

cross_tab = pd.crosstab(
    labels["KMeans"],
    labels["GMM"],
    rownames=["KMeans"],
    colnames=["GMM"]
)

print("\nCluster assignment comparison:")
print(cross_tab)

# 7. Save results
output_dir = ROOT / "clustering" / "results" / "cluster_profiles"
output_dir.mkdir(parents=True, exist_ok=True)

pd.concat(profile_rows).to_csv(
    output_dir / "pilot_cluster_profiles.csv",
    index=False
)

cross_tab.to_csv(
    output_dir / "pilot_assignment_comparison.csv"
)

print("\nFILES SAVED:")
print(output_dir / "pilot_cluster_profiles.csv")
print(output_dir / "pilot_assignment_comparison.csv")
print("\nPROFILE ANALYSIS COMPLETE")
