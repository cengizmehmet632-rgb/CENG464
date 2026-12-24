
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

X, y, folds, ftypes = load_inputs(
    data_dir=str(ROOT / "data"),
    drop_identical_duplicates=True,
    meta_dir=str(ROOT / "data")
)

analysis = pd.read_csv(
    ROOT / "clustering" / "results" /
    "cluster_profiles" / "common_feature_analysis.csv"
)

common_features = analysis.loc[
    analysis["common_80"], "feature"
].tolist()

common_features = [
    col for col in common_features
    if col in X.columns and col not in
    ["FORMTYPE", "flourishing_all4", "child_id"]
]

X_common = X[common_features]

common_types = {
    "numeric": [
        col for col in ftypes["numeric"]
        if col in common_features
    ],
    "categorical": [
        col for col in ftypes["categorical"]
        if col in common_features
    ]
}

train_idx, test_idx = next(cv_splits(folds))[1]

preprocessor = build_preprocessor(
    common_types,
    encoding="onehot",
    scale=True
)

Z = preprocessor.fit_transform(X_common.iloc[train_idx])
A = Z.to_numpy(dtype=np.float32)

# Fit clustering algorithms without using the target
kmeans = KMeans(
    n_clusters=2,
    n_init=10,
    random_state=42
)
kmeans_labels = kmeans.fit_predict(A)

gmm = GaussianMixture(
    n_components=2,
    covariance_type="diag",
    n_init=3,
    random_state=42,
    reg_covar=1e-5
)
gmm_labels = gmm.fit_predict(A)

# Target is used only after clustering, for profiling
target = y.iloc[train_idx].reset_index(drop=True)

profiles = []

for algorithm, labels in [
    ("KMeans", kmeans_labels),
    ("GMM_diag", gmm_labels)
]:
    frame = pd.DataFrame({
        "cluster": labels,
        "flourishing": target
    })

    profile = frame.groupby("cluster").agg(
        size=("flourishing", "size"),
        flourishing_rate=("flourishing", "mean")
    ).reset_index()

    profile.insert(0, "algorithm", algorithm)
    profiles.append(profile)

    print("\n", algorithm)
    print(profile.to_string(index=False))

ari = adjusted_rand_score(kmeans_labels, gmm_labels)

print("\nKMeans vs GMM ARI:", round(ari, 4))

comparison = pd.crosstab(
    pd.Series(kmeans_labels, name="KMeans"),
    pd.Series(gmm_labels, name="GMM")
)

print("\nAssignment comparison:")
print(comparison)

out_dir = ROOT / "clustering" / "results" / "cluster_profiles"
out_dir.mkdir(parents=True, exist_ok=True)

pd.concat(profiles).to_csv(
    out_dir / "common_pilot_cluster_profiles.csv",
    index=False
)

comparison.to_csv(
    out_dir / "common_pilot_assignment_comparison.csv"
)

print("\nFILES SAVED")
print("common_pilot_cluster_profiles.csv")
print("common_pilot_assignment_comparison.csv")
print("PROFILE PILOT COMPLETE")
