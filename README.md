# Clustering Analysis — NSCH Flourishing Project

## 1. Overview

This project investigates clustering structures in the 2023 National Survey of Children's Health (NSCH) dataset and examines how feature selection affects cluster quality and the distribution of child flourishing outcomes.

Three clustering algorithms are evaluated:

- K-Means
- Agglomerative Hierarchical Clustering (Ward linkage)
- Gaussian Mixture Model (GMM)

The experiments use five predefined folds and evaluate cluster counts from 2 to 10.

Two main feature strategies are investigated:

- **Full-feature baseline:** clustering using 401 common features.
- **Reduced-feature experiments:** clustering using feature subsets selected by Mutual Information (MI), L1-regularized Logistic Regression, and Random Forest, with requested subset sizes of 10, 25, 50, and 100.

## 2. Dataset

The cleaned dataset must be placed in the `data/` directory.

Required files:

- `nsch_clean_v2.csv`
- `folds.csv`
- `variable_audit.csv`

After duplicate removal, the dataset contains 1,978 observations.

The full-feature baseline uses 401 common features. The target variable (`flourishing_all4`), respondent identifier (`child_id`), and survey form variable (`FORMTYPE`) are excluded from clustering.

**Note:** Dataset files are not included in the Git repository. They must be supplied separately.

## 3. Project Structure

```text
CENG464_Project/
|-- data/                         # Dataset and metadata (provided separately)
|-- clustering/
|   |-- archive/
|   |   |-- pilot/                # Historical pilot scripts and outputs
|   |-- logs/
|   |-- results/                  # Full-feature baseline
|   |   |-- fold_metrics/
|   |   |-- cluster_profiles/
|   |   |-- figures/
|   |-- results_age_corrected/    # Age-corrected baseline
|   |-- results_reduced/          # Reduced-feature experiments
|   |   |-- fold_metrics/
|   |   |-- cluster_profiles/
|   |-- scripts/                  # Main experiment and analysis scripts
|-- literature/
|-- report/
|-- presentation/
|-- README.md
|-- requirements.txt
```

## 4. Requirements and Installation

The project uses Python and the following packages:

- NumPy
- pandas
- SciPy
- scikit-learn
- Matplotlib

Install the pinned package versions with:

```bash
python -m pip install -r requirements.txt
```

## 5. Preprocessing

Preprocessing is performed separately within each training fold.

- Numerical features: median imputation and standardization.
- Categorical features: most-frequent imputation and one-hot encoding.
- Rare categories are handled using a minimum frequency of 10.
- Unknown categories are handled by the encoder.

Age-related special missing-value codes are corrected before clustering, and missingness indicators are retained where appropriate.

All preprocessing transformations are fitted on the training partition.

## 6. Feature Selection and Experimental Design

The full-feature baseline uses 401 common features after excluding `FORMTYPE`, `flourishing_all4`, and `child_id`.

The reduced-feature experiments evaluate three feature-selection approaches:

- Mutual Information (MI)
- L1-regularized Logistic Regression
- Random Forest

Requested feature subset sizes are 10, 25, 50, and 100.

Feature selection is performed independently within each training fold. These selection methods use the training-fold target (`flourishing_all4`) to rank or select features.

**Important methodological distinction:** The clustering algorithms do not receive the target variable as an input. However, reduced-feature selection is target-guided because it uses training-fold target labels. Therefore, reduced-feature clustering should not be interpreted as entirely target-independent unsupervised discovery.

## 7. Algorithms and Experimental Settings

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

## 8. Evaluation Metrics

The following metrics are calculated:

- Silhouette Score
- Davies–Bouldin Index
- Calinski–Harabasz Index
- K-Means inertia
- GMM AIC and BIC
- Adjusted Rand Index (ARI) for comparing algorithm assignments

Internal clustering metrics are evaluated on training partitions. The five-fold procedure examines the consistency of internal results, not held-out predictive performance.

ARI measures agreement between clustering algorithms; it does not measure agreement with the flourishing target.

## 9. Main Outputs

All output paths below are relative to `clustering/`.

### Full-feature baseline

Located in `results/`:

- `fold_metrics/`: fold-level metrics and algorithm agreement.
- `cluster_profiles/`: cluster profiles, feature associations, and missingness diagnostics.
- `figures/`: internal metric comparison plots.

### Age-corrected baseline

Located in `results_age_corrected/`:

- Fold-level clustering metrics.
- Cluster profiles.
- Algorithm agreement summaries.
- Updated diagnostic figures.

### Reduced-feature experiments

Located in `results_reduced/`:

- `fold_metrics/`: reduced clustering metrics, ARI results, feature-set audit, and full-versus-reduced comparisons.
- `cluster_profiles/`: reduced-feature cluster profiles.

Historical pilot scripts and their outputs are preserved under `archive/pilot/` and are not part of the main experiment workflow. A pre-correction baseline backup may be retained locally under `results_before_age_fix_20261224_214716/`; this backup is excluded from the Git repository.

## 10. Running the Experiments

Run commands from the project root.

Full-feature baseline:

```bash
python clustering/scripts/run_full_clustering.py
```

Age-corrected baseline:

```bash
python clustering/scripts/run_age_corrected_clustering.py
```

Reduced-feature experiments:

```bash
python clustering/scripts/run_reduced_clustering.py
```

The scripts determine the project root from their own file location. Required dataset and metadata files must be available in `data/`.

## 11. Interpretation Notes

Internal clustering metrics do not establish that clusters represent meaningful real-world categories.

The full-feature baseline excludes the target from clustering and uses it only for post-clustering descriptive profiling.

In reduced-feature experiments, target labels are used during feature selection within each training fold. Consequently, differences in flourishing rates between reduced-feature clusters are descriptive and must be interpreted in light of this target-guided selection process.

Feature associations are descriptive and should not be interpreted as causal relationships.

A higher internal clustering score does not necessarily imply stronger separation in the flourishing outcome. Geometric cluster quality and target-outcome separation are distinct aspects of the analysis.

## 12. Reproducibility

- Fixed random seeds are used where applicable.
- Package versions are specified in `requirements.txt`.
- Preprocessing is fitted separately within each training fold.
- Feature selection is performed within training folds.
- Dataset files are maintained separately from the Git repository.
- Historical pilot scripts and outputs are retained under `clustering/archive/pilot/`.