import sys
import json
import warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "clustering" / "scripts"
RESULTS = ROOT / "clustering" / "results_reduced"
FEATURE_JSON = ROOT / "clustering" / "feature_sets.json"

sys.path.insert(0, str(SCRIPT_DIR))
from preprocess import load_inputs, build_preprocessor, cv_splits

warnings.filterwarnings("ignore")

METRICS_DIR = RESULTS / "fold_metrics"
PROFILES_DIR = RESULTS / "cluster_profiles"
for folder in (METRICS_DIR, PROFILES_DIR):
    folder.mkdir(parents=True, exist_ok=True)

K_VALUES = range(2, 11)
SILHOUETTE_SAMPLE = 1000
RANDOM_STATE = 42
METHODS = ("MI", "L1-LR", "RF")
SIZES = ("10", "25", "50", "100")
FORBIDDEN = {
    "FORMTYPE", "flourishing_all4", "child_id",
    "K6Q71_R", "K7Q82_R", "K7Q83_R", "K7Q84_R", "K7Q85_R",
    "FWC", "STRATUM", "FIPSST", "flrsh6to17ct",
}

print("=" * 72)
print("REDUCED-FEATURE CLUSTERING EXPERIMENT")
print("=" * 72)

if not FEATURE_JSON.is_file():
    raise FileNotFoundError(f"Feature selection JSON not found: {FEATURE_JSON}")

feature_sets = json.loads(FEATURE_JSON.read_text(encoding="utf-8"))
if set(feature_sets) != set(METHODS):
    raise ValueError(f"Unexpected methods in feature_sets.json: {list(feature_sets)}")

X, y, folds, ftypes = load_inputs(
    data_dir=str(ROOT / "data"),
    drop_identical_duplicates=True,
    meta_dir=str(ROOT / "data"),
)

print("Observations:", len(X))
print("Methods:", ", ".join(METHODS))
print("Feature sizes:", ", ".join(SIZES))
print("Folds: 5 | Algorithms: 3 | k: 2-10")
print("Target excluded from clustering: YES")
print("FORMTYPE excluded from clustering: YES")
print("Age special-code correction: YES (when age feature is selected)")
print("Output:", RESULTS)

metric_rows = []
profile_rows = []
ari_rows = []
feature_audit_rows = []

for method in METHODS:
    for size in SIZES:
        print("\n" + "#" * 72)
        print(f"METHOD: {method} | REQUESTED FEATURES: {size}")
        print("#" * 72)

        fold_lists = feature_sets[method][size]
        if set(fold_lists) != {"0", "1", "2", "3", "4"}:
            raise ValueError(f"{method}/{size}: expected fold keys 0..4")

        for fold, (train_idx, test_idx) in cv_splits(folds):
            raw_features = fold_lists[str(fold)]
            if len(raw_features) != int(size):
                raise ValueError(
                    f"{method}/{size}/fold {fold}: expected {size} features, "
                    f"found {len(raw_features)}"
                )

            # Keep the original JSON unchanged; apply exclusions only in memory.
            selected = [
                col for col in raw_features
                if col not in FORBIDDEN and col in X.columns
            ]
            removed = [col for col in raw_features if col not in selected]

            if not selected:
                raise ValueError(f"{method}/{size}/fold {fold}: no usable features")
            if len(selected) != len(set(selected)):
                raise ValueError(f"{method}/{size}/fold {fold}: duplicate features")

            X_fold = X[selected].copy()

            # Correct age special codes only when that age variable is selected.
            age_flags = []
            age_special_codes = {
                "A1_AGE": [999],
                "A2_AGE": [995, 999],
            }
            for col, special_codes in age_special_codes.items():
                if col in X_fold.columns:
                    missing_mask = X_fold[col].isin(special_codes)
                    flag = col + "_WAS_MISSING"
                    X_fold[flag] = missing_mask.astype("int8")
                    X_fold.loc[missing_mask, col] = np.nan
                    age_flags.append(flag)

            numeric = [c for c in ftypes["numeric"] if c in selected]
            categorical = [c for c in ftypes["categorical"] if c in selected]
            categorical.extend(age_flags)
            feature_types = {
                "numeric": numeric,
                "categorical": categorical,
            }

            X_train = X_fold.iloc[train_idx].copy()
            y_train = y.iloc[train_idx].reset_index(drop=True)

            preprocessor = build_preprocessor(
                feature_types,
                encoding="onehot",
                scale=True,
            )
            Z = preprocessor.fit_transform(X_train)
            A = Z.to_numpy(dtype=np.float32)

            if not np.isfinite(A).all():
                raise ValueError(
                    f"Non-finite values: {method}/{size}/fold {fold}"
                )

            feature_audit_rows.append({
                "method": method,
                "requested_size": int(size),
                "fold": fold,
                "selected_features_before_exclusion": len(raw_features),
                "features_removed": "|".join(removed),
                "features_used": len(selected),
                "age_flags_added": "|".join(age_flags),
                "numeric_features": len(numeric),
                "categorical_features": len(categorical),
                "encoded_columns": A.shape[1],
                "training_rows": A.shape[0],
            })

            print(
                f"  Fold {fold}: {len(selected)} source features, "
                f"{A.shape[1]} encoded columns, {A.shape[0]} training rows"
            )

            for k in K_VALUES:
                # Reset for each k: ARI compares algorithms at the same k only.
                assignments = {}
                models = [
                    (
                        "KMeans",
                        KMeans(
                            n_clusters=k,
                            n_init=10,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                    (
                        "Agglomerative_Ward",
                        AgglomerativeClustering(
                            n_clusters=k,
                            linkage="ward",
                            metric="euclidean",
                        ),
                    ),
                    (
                        "GMM_diag",
                        GaussianMixture(
                            n_components=k,
                            covariance_type="diag",
                            n_init=3,
                            random_state=RANDOM_STATE,
                            reg_covar=1e-5,
                        ),
                    ),
                ]

                for name, model in models:
                    if name == "GMM_diag":
                        model.fit(A)
                        labels = model.predict(A)
                    else:
                        labels = model.fit_predict(A)

                    actual_k = len(np.unique(labels))
                    if actual_k < 2:
                        raise ValueError(
                            f"Only {actual_k} cluster(s): "
                            f"{method}/{size}/fold {fold}/{name}/k={k}"
                        )

                    sil = silhouette_score(
                        A,
                        labels,
                        sample_size=min(SILHOUETTE_SAMPLE, len(A)),
                        random_state=RANDOM_STATE,
                    )
                    db = davies_bouldin_score(A, labels)
                    ch = calinski_harabasz_score(A, labels)

                    metric_rows.append({
                        "method": method,
                        "requested_size": int(size),
                        "fold": fold,
                        "algorithm": name,
                        "k": k,
                        "actual_clusters": actual_k,
                        "silhouette": sil,
                        "davies_bouldin": db,
                        "calinski_harabasz": ch,
                        "inertia": (
                            float(model.inertia_) if name == "KMeans" else np.nan
                        ),
                        "bic": (
                            float(model.bic(A)) if name == "GMM_diag" else np.nan
                        ),
                        "aic": (
                            float(model.aic(A)) if name == "GMM_diag" else np.nan
                        ),
                    })

                    assignments[name] = labels.copy()

                    for cluster in sorted(np.unique(labels)):
                        mask = labels == cluster
                        profile_rows.append({
                            "method": method,
                            "requested_size": int(size),
                            "fold": fold,
                            "algorithm": name,
                            "k": k,
                            "cluster": int(cluster),
                            "size": int(mask.sum()),
                            "cluster_share": float(mask.mean()),
                            "flourishing_rate": float(y_train[mask].mean()),
                        })

                for (name_a, labels_a), (name_b, labels_b) in combinations(
                    assignments.items(), 2
                ):
                    ari_rows.append({
                        "method": method,
                        "requested_size": int(size),
                        "fold": fold,
                        "k": k,
                        "algorithm_a": name_a,
                        "algorithm_b": name_b,
                        "ari": adjusted_rand_score(labels_a, labels_b),
                    })

                print(
                    f"    k={k}: "
                    + ", ".join(
                        f"{r['algorithm']}={r['silhouette']:.4f}"
                        for r in metric_rows[-3:]
                    )
                )

# Save fold-level outputs.
metrics = pd.DataFrame(metric_rows)
profiles = pd.DataFrame(profile_rows)
ari = pd.DataFrame(ari_rows)
feature_audit = pd.DataFrame(feature_audit_rows)

metrics.to_csv(METRICS_DIR / "reduced_fold_metrics.csv", index=False)
profiles.to_csv(PROFILES_DIR / "reduced_cluster_profiles.csv", index=False)
ari.to_csv(METRICS_DIR / "reduced_algorithm_ari.csv", index=False)
feature_audit.to_csv(METRICS_DIR / "feature_set_audit.csv", index=False)

# Summaries across the five folds.
summary = (
    metrics.groupby(["method", "requested_size", "algorithm", "k"])
    .agg(
        silhouette_mean=("silhouette", "mean"),
        silhouette_std=("silhouette", "std"),
        db_mean=("davies_bouldin", "mean"),
        db_std=("davies_bouldin", "std"),
        ch_mean=("calinski_harabasz", "mean"),
        ch_std=("calinski_harabasz", "std"),
        inertia_mean=("inertia", "mean"),
        bic_mean=("bic", "mean"),
        aic_mean=("aic", "mean"),
    )
    .reset_index()
)
summary.to_csv(METRICS_DIR / "reduced_clustering_summary.csv", index=False)

ari_summary = (
    ari.groupby([
        "method", "requested_size", "k", "algorithm_a", "algorithm_b"
    ])
    .agg(ari_mean=("ari", "mean"), ari_std=("ari", "std"))
    .reset_index()
)
ari_summary.to_csv(
    METRICS_DIR / "reduced_algorithm_ari_summary.csv",
    index=False,
)

# Best configuration within each method/size, ranked by mean silhouette.
best = (
    summary.sort_values(
        ["method", "requested_size", "silhouette_mean"],
        ascending=[True, True, False],
    )
    .groupby(["method", "requested_size"], as_index=False)
    .head(1)
    .sort_values(["method", "requested_size"])
)
best.to_csv(METRICS_DIR / "best_reduced_configurations.csv", index=False)

print("\n" + "=" * 72)
print("REDUCED-FEATURE EXPERIMENT COMPLETE")
print("=" * 72)
print("Model runs:", len(metrics))
print("Expected model runs: 1620")
print("Feature-set preparations:", len(feature_audit))
print("Expected preparations: 60")
print("\nBEST CONFIGURATIONS BY METHOD AND SIZE")
print(best.to_string(index=False))
print("\nOUTPUT FILES")
for path in sorted(RESULTS.rglob("*.csv")):
    print(path)
