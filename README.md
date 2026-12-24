# Clustering Analysis — NSCH Flourishing Project

## Overview

This module performs unsupervised clustering analysis on the NSCH 2023 dataset to investigate whether meaningful groups of observations can be identified.

Three clustering algorithms are evaluated:

- K-Means
- Agglomerative Hierarchical Clustering (Ward linkage)
- Gaussian Mixture Model (GMM)

The experiments use five predefined folds and evaluate cluster counts from 2 to 10.

## Dataset

The cleaned dataset is located in `data/`.

Required files:

- `nsch_clean_v2.csv`
- `folds.csv`
- `variable_audit.csv`

After duplicate removal, the dataset contains 1,978 observations.

The clustering baseline uses 401 common features. The target variable (`flourishing_all4`) and respondent identifier (`child_id`) are excluded from clustering. `FORMTYPE` is also excluded to reduce survey-form-related clustering effects.

## Project Structure

```text
CENG464_Project/
├── data/
│   ├── nsch_clean_v2.csv
│   ├── folds.csv
│   └── variable_audit.csv
├── clustering/
│   ├── scripts/
│   ├── results/
│   │   ├── fold_metrics/
│   │   ├── cluster_profiles/
│   │   └── figures/
│   └── logs/
├── literature/
├── report/
└── presentation/
```

## Requirements

The experiments were developed using Python and the following packages:

- NumPy
- pandas
- SciPy
- scikit-learn
- Matplotlib

Install dependencies using:

```bash
python -m pip install numpy pandas scipy scikit-learn matplotlib
```

## Preprocessing

Preprocessing is performed separately within each training fold.

- Numerical features: median imputation and standardization.
- Categorical features: most-frequent imputation and one-hot encoding.
- Rare categories are handled using a minimum frequency of 10.
- Unknown categories are handled by the encoder.

The target variable is used only for post-clustering descriptive profiling.

## Algorithms and Experimental Settings

### K-Means

- Cluster counts: 2–10
- Initializations: 10
- Random state: 42

### Agglomerative Clustering

- Linkage: Ward
- Distance: Euclidean
- Cluster counts: 2–10

### Gaussian Mixture Model

- Components: 2–10
- Covariance type: diagonal
- Initializations: 3
- Random state: 42
- Regularization: 1e-5

## Evaluation Metrics

The following metrics are calculated:

- Silhouette Score
- Davies–Bouldin Index
- Calinski–Harabasz Index
- K-Means inertia
- GMM AIC and BIC
- Adjusted Rand Index (ARI) for comparing algorithm assignments

The internal clustering metrics are evaluated on each training partition. The five-fold procedure is used to examine the consistency of internal results, not held-out predictive performance.

## Main Outputs

### Fold Metrics

Located in `results/fold_metrics/`:

- `full_fold_metrics.csv`
- `clustering_summary.csv`
- `algorithm_ari.csv`
- `algorithm_ari_summary.csv`

### Cluster Profiles

Located in `results/cluster_profiles/`:

- Cluster-level flourishing profiles
- Feature-cluster associations
- Feature and missingness diagnostics

### Figures

Located in `results/figures/`:

- `silhouette_comparison.png`
- `davies_bouldin_comparison.png`
- `calinski_harabasz_comparison.png`
- `kmeans_elbow.png`
- `gmm_information_criteria.png`

## Running the Main Experiment

From the project root, run:

```bash
python clustering/scripts/run_full_clustering.py
```

The dataset and metadata paths must be configured consistently with the project directory. See `preprocess.py` and `run_full_clustering.py` for the implementation details.

## Interpretation Notes

Internal clustering metrics do not establish that clusters represent meaningful real-world categories.

The target variable is excluded from clustering and is used only after clustering to describe flourishing rates. Feature associations are descriptive and should not be interpreted as causal relationships.

The baseline feature-set experiment is separate from the reduced-feature comparison. Results from additional feature-selection methods should be incorporated when those feature sets become available.