
import sys
import warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "clustering" / "scripts"
RESULTS = ROOT / "clustering" / "results_age_corrected"

sys.path.insert(0, str(SCRIPT_DIR))

from preprocess import load_inputs, build_preprocessor, cv_splits

warnings.filterwarnings("ignore")

METRICS_DIR = RESULTS / "fold_metrics"
PROFILES_DIR = RESULTS / "cluster_profiles"
FIGURES_DIR = RESULTS / "figures"

for folder in [METRICS_DIR, PROFILES_DIR, FIGURES_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("FULL CLUSTERING EXPERIMENT")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

X, y, folds, ftypes = load_inputs(
    data_dir=str(ROOT / "data"),
    drop_identical_duplicates=True,
    meta_dir=str(ROOT / "data")
)

analysis = pd.read_csv(
    ROOT / "clustering" / "results" / "cluster_profiles" / "common_feature_analysis.csv"
)

features = analysis.loc[
    analysis["common_80"], "feature"
].tolist()

features = [
    col for col in features
    if col in X.columns
    and col not in ["FORMTYPE", "flourishing_all4", "child_id"]
]

X = X[features].copy()

# Correct invalid age response codes without modifying the source CSV.
for col, special_codes in {"A1_AGE": [999], "A2_AGE": [995, 999]}.items():
    missing_mask = X[col].isin(special_codes)
    X[col + "_WAS_MISSING"] = missing_mask.astype("int8")
    X.loc[missing_mask, col] = np.nan


common_types = {
    "numeric": [c for c in ftypes["numeric"] if c in features],
    "categorical": [c for c in ftypes["categorical"] if c in features]
}
common_types["categorical"].extend(["A1_AGE_WAS_MISSING", "A2_AGE_WAS_MISSING"])

assert len(features) == 401, (
    f"Expected 401 common features, found {len(features)}"
)
assert "FORMTYPE" not in X.columns
assert "flourishing_all4" not in X.columns

print("Observations:", len(X))
print("Features:", len(features))
print("Numeric:", len(common_types["numeric"]))
print("Categorical:", len(common_types["categorical"]))
print("Target excluded from clustering: YES")
print("FORMTYPE excluded: YES")

# --------------------------------------------------
# 2. EXPERIMENT SETTINGS
# --------------------------------------------------

K_VALUES = range(2, 11)
SILHOUETTE_SAMPLE = 1000
RANDOM_STATE = 42

metric_rows = []
profile_rows = []
ari_rows = []
assignment_store = {}

# --------------------------------------------------
# 3. FIVE-FOLD CLUSTERING
# --------------------------------------------------

for fold, (train_idx, test_idx) in cv_splits(folds):

    print("\n" + "=" * 55)
    print("FOLD:", fold)
    print("=" * 55)

    X_train = X.iloc[train_idx].copy()
    y_train = y.iloc[train_idx].reset_index(drop=True)

    # Fit preprocessing on training fold only
    preprocessor = build_preprocessor(
        common_types,
        encoding="onehot",
        scale=True
    )

    Z = preprocessor.fit_transform(X_train)
    A = Z.to_numpy(dtype=np.float32)

    print("Training matrix:", A.shape)

    for k in K_VALUES:

        print("\n  k =", k)

        models = [
            (
                "KMeans",
                KMeans(
                    n_clusters=k,
                    n_init=10,
                    random_state=RANDOM_STATE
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
                    random_state=RANDOM_STATE,
                    reg_covar=1e-5
                )
            )
        ]

        for name, model in models:

            labels = model.fit_predict(A)
            actual_k = len(np.unique(labels))

            sil = silhouette_score(
                A,
                labels,
                sample_size=min(SILHOUETTE_SAMPLE, len(A)),
                random_state=RANDOM_STATE
            )

            db = davies_bouldin_score(A, labels)
            ch = calinski_harabasz_score(A, labels)

            inertia = (
                float(model.inertia_)
                if name == "KMeans"
                else np.nan
            )

            bic = (
                float(model.bic(A))
                if name == "GMM_diag"
                else np.nan
            )

            aic = (
                float(model.aic(A))
                if name == "GMM_diag"
                else np.nan
            )

            metric_rows.append({
                "fold": fold,
                "algorithm": name,
                "k": k,
                "actual_clusters": actual_k,
                "silhouette": sil,
                "davies_bouldin": db,
                "calinski_harabasz": ch,
                "inertia": inertia,
                "bic": bic,
                "aic": aic
            })

            assignment_store[(fold, name, k)] = labels.copy()

            for cluster in sorted(np.unique(labels)):

                mask = labels == cluster

                profile_rows.append({
                    "fold": fold,
                    "algorithm": name,
                    "k": k,
                    "cluster": int(cluster),
                    "size": int(mask.sum()),
                    "cluster_share": float(mask.mean()),
                    "flourishing_rate": float(y_train[mask].mean())
                })

            print(
                name,
                "| Silhouette:", round(sil, 4),
                "| DB:", round(db, 4),
                "| CH:", round(ch, 2)
            )

        # Compare algorithms on the same fold and k
        for (name_a, labels_a), (name_b, labels_b) in combinations(
            [
                (name, assignment_store[(fold, name, k)])
                for name, _ in models
            ],
            2
        ):
            ari_rows.append({
                "fold": fold,
                "k": k,
                "algorithm_a": name_a,
                "algorithm_b": name_b,
                "ari": adjusted_rand_score(labels_a, labels_b)
            })

# --------------------------------------------------
# 4. SAVE RAW RESULTS
# --------------------------------------------------

metrics = pd.DataFrame(metric_rows)
profiles = pd.DataFrame(profile_rows)
ari = pd.DataFrame(ari_rows)

metrics.to_csv(
    METRICS_DIR / "full_fold_metrics.csv",
    index=False
)

profiles.to_csv(
    PROFILES_DIR / "full_cluster_profiles.csv",
    index=False
)

ari.to_csv(
    METRICS_DIR / "algorithm_ari.csv",
    index=False
)

# --------------------------------------------------
# 5. FOLD SUMMARY
# --------------------------------------------------

summary = (
    metrics.groupby(["algorithm", "k"])
    .agg(
        silhouette_mean=("silhouette", "mean"),
        silhouette_std=("silhouette", "std"),
        db_mean=("davies_bouldin", "mean"),
        db_std=("davies_bouldin", "std"),
        ch_mean=("calinski_harabasz", "mean"),
        ch_std=("calinski_harabasz", "std"),
        inertia_mean=("inertia", "mean"),
        bic_mean=("bic", "mean"),
        aic_mean=("aic", "mean")
    )
    .reset_index()
)

summary.to_csv(
    METRICS_DIR / "clustering_summary.csv",
    index=False
)

ari_summary = (
    ari.groupby(["k", "algorithm_a", "algorithm_b"])
    .agg(
        ari_mean=("ari", "mean"),
        ari_std=("ari", "std")
    )
    .reset_index()
)

ari_summary.to_csv(
    METRICS_DIR / "algorithm_ari_summary.csv",
    index=False
)

# --------------------------------------------------
# 6. BEST INTERNAL-METRIC CANDIDATE
# --------------------------------------------------

best = summary.sort_values(
    "silhouette_mean",
    ascending=False
).iloc[0]

best_algorithm = best["algorithm"]
best_k = int(best["k"])

print("\n" + "=" * 65)
print("BEST INTERNAL-METRIC CANDIDATE")
print("=" * 65)
print("Algorithm:", best_algorithm)
print("k:", best_k)
print("Mean silhouette:", round(best["silhouette_mean"], 4))
print("Mean DB:", round(best["db_mean"], 4))
print("Mean CH:", round(best["ch_mean"], 2))

# --------------------------------------------------
# 7. PLOT METRICS
# --------------------------------------------------

for metric, ylabel, filename in [
    ("silhouette_mean", "Mean Silhouette", "silhouette_comparison.png"),
    ("db_mean", "Mean Davies-Bouldin", "davies_bouldin_comparison.png"),
    ("ch_mean", "Mean Calinski-Harabasz", "calinski_harabasz_comparison.png")
]:

    plt.figure(figsize=(10, 6))

    for algorithm in summary["algorithm"].unique():
        part = summary[summary["algorithm"] == algorithm]
        plt.plot(
            part["k"],
            part[metric],
            marker="o",
            label=algorithm
        )

    plt.xlabel("Number of clusters (k)")
    plt.ylabel(ylabel)
    plt.xticks(list(K_VALUES))
    plt.title(ylabel + " by Algorithm")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=200)
    plt.close()

# K-Means elbow curve
km = summary[summary["algorithm"] == "KMeans"]

plt.figure(figsize=(8, 5))
plt.plot(km["k"], km["inertia_mean"], marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Mean K-Means inertia")
plt.title("K-Means Elbow Curve")
plt.xticks(list(K_VALUES))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "kmeans_elbow.png", dpi=200)
plt.close()

# GMM information criteria
gm = summary[summary["algorithm"] == "GMM_diag"]

plt.figure(figsize=(8, 5))
plt.plot(gm["k"], gm["bic_mean"], marker="o", label="BIC")
plt.plot(gm["k"], gm["aic_mean"], marker="s", label="AIC")
plt.xlabel("Number of components (k)")
plt.ylabel("Information criterion")
plt.title("GMM Model Selection")
plt.xticks(list(K_VALUES))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "gmm_information_criteria.png", dpi=200)
plt.close()

# --------------------------------------------------
# 8. BEST CANDIDATE FLOURISHING PROFILE
# --------------------------------------------------

best_profiles = profiles[
    (profiles["algorithm"] == best_algorithm)
    & (profiles["k"] == best_k)
]

best_profiles.to_csv(
    PROFILES_DIR / "best_candidate_profiles.csv",
    index=False
)

profile_summary = (
    best_profiles.groupby("cluster")
    .agg(
        mean_size=("size", "mean"),
        mean_cluster_share=("cluster_share", "mean"),
        mean_flourishing_rate=("flourishing_rate", "mean"),
        std_flourishing_rate=("flourishing_rate", "std")
    )
    .reset_index()
)

profile_summary.to_csv(
    PROFILES_DIR / "best_candidate_profile_summary.csv",
    index=False
)

# --------------------------------------------------
# 9. FEATURE ASSOCIATION FOR BEST CANDIDATE
# --------------------------------------------------

from scipy.stats import chi2_contingency

def cramers_v(x, labels):
    table = pd.crosstab(x, labels)

    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan

    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    denom = min(table.shape[0] - 1, table.shape[1] - 1)

    if n == 0 or denom == 0:
        return np.nan

    return float(np.sqrt(chi2 / (n * denom)))


def eta_squared(x, labels):
    frame = pd.DataFrame({
        "x": pd.to_numeric(x, errors="coerce"),
        "cluster": labels
    }).dropna()

    if frame["cluster"].nunique() < 2:
        return np.nan

    overall = frame["x"].mean()
    total = ((frame["x"] - overall) ** 2).sum()

    if total == 0:
        return np.nan

    between = sum(
        len(group) * (group.mean() - overall) ** 2
        for _, group in frame.groupby("cluster")["x"]
    )

    return float(between / total)


association_rows = []

for fold, (train_idx, test_idx) in cv_splits(folds):

    labels = assignment_store[(fold, best_algorithm, best_k)]
    X_fold = X.iloc[train_idx].reset_index(drop=True)

    for col in features:

        if col in common_types["numeric"]:
            value = eta_squared(X_fold[col], labels)
            method = "Eta_squared"
        else:
            value = cramers_v(X_fold[col], labels)
            method = "Cramers_V"

        association_rows.append({
            "fold": fold,
            "feature": col,
            "method": method,
            "association": value,
            "algorithm": best_algorithm,
            "k": best_k
        })

associations = pd.DataFrame(association_rows)

associations.to_csv(
    PROFILES_DIR / "best_candidate_feature_associations_by_fold.csv",
    index=False
)

association_summary = (
    associations.groupby(["feature", "method"])
    .agg(
        mean_association=("association", "mean"),
        std_association=("association", "std")
    )
    .reset_index()
    .sort_values("mean_association", ascending=False)
)

association_summary.to_csv(
    PROFILES_DIR / "best_candidate_feature_associations.csv",
    index=False
)

# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("TOP 10 CONFIGURATIONS BY MEAN SILHOUETTE")
print("=" * 65)

print(
    summary.sort_values(
        "silhouette_mean",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nBEST CANDIDATE CLUSTER PROFILES")
print(profile_summary.to_string(index=False))

print("\nTOP 15 FEATURE ASSOCIATIONS")
print(
    association_summary.head(15).to_string(index=False)
)

print("\nOUTPUT FOLDERS:")
print(METRICS_DIR)
print(PROFILES_DIR)
print(FIGURES_DIR)

print("\nFULL CLUSTERING EXPERIMENT COMPLETE")
