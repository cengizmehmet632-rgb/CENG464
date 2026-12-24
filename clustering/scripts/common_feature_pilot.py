
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

ROOT = Path.home() / "Desktop" / "CENG464_Project"
sys.path.insert(0, str(ROOT / "clustering" / "scripts"))

from preprocess import load_inputs, build_preprocessor, cv_splits

warnings.filterwarnings("ignore")

X, y, folds, ftypes = load_inputs(
    data_dir=str(ROOT / "data"),
    drop_identical_duplicates=True,
    meta_dir=str(ROOT / "data")
)

# Common features: at least 80% observed in every form
analysis = pd.read_csv(
    ROOT / "clustering" / "results" /
    "cluster_profiles" / "common_feature_analysis.csv"
)

common_features = analysis.loc[
    analysis["common_80"], "feature"
].tolist()

# Explicitly exclude survey form and target
common_features = [
    col for col in common_features
    if col in X.columns
    and col != "FORMTYPE"
    and col != "flourishing_all4"
    and col != "child_id"
]

X_common = X[common_features].copy()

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

print("COMMON FEATURE PILOT START")
print("Selected features:", len(common_features))
print("Numeric:", len(common_types["numeric"]))
print("Categorical:", len(common_types["categorical"]))
print("FORMTYPE included:", "FORMTYPE" in X_common.columns)

train_idx, test_idx = next(cv_splits(folds))[1]

preprocessor = build_preprocessor(
    common_types,
    encoding="onehot",
    scale=True
)

Z = preprocessor.fit_transform(X_common.iloc[train_idx])
A = Z.to_numpy(dtype=np.float32)

print("Training matrix:", A.shape)

results = []

for k in range(2, 11):

    models = [
        (
            "KMeans",
            KMeans(
                n_clusters=k,
                n_init=10,
                random_state=42
            )
        ),
        (
            "Agglomerative_Ward",
            AgglomerativeClustering(
                n_clusters=k,
                linkage="ward",
                metric="euclidean"
            )
        ),
        (
            "GMM_diag",
            GaussianMixture(
                n_components=k,
                covariance_type="diag",
                n_init=3,
                random_state=42,
                reg_covar=1e-5
            )
        )
    ]

    for name, model in models:

        labels = model.fit_predict(A)
        n_clusters = len(np.unique(labels))

        if 1 < n_clusters < len(A):
            silhouette = silhouette_score(A, labels)
            db = davies_bouldin_score(A, labels)
            ch = calinski_harabasz_score(A, labels)
        else:
            silhouette = db = ch = float("nan")

        results.append({
            "algorithm": name,
            "k": k,
            "silhouette": silhouette,
            "davies_bouldin": db,
            "calinski_harabsaz": ch
        })

        print(
            name,
            "k=", k,
            "silhouette=", round(silhouette, 4),
            "DB=", round(db, 4),
            "CH=", round(ch, 2)
        )

output = (
    ROOT / "clustering" / "results" /
    "common_feature_pilot_results.csv"
)

pd.DataFrame(results).to_csv(output, index=False)

print("SAVED:", output)
print("COMMON FEATURE PILOT COMPLETE")
