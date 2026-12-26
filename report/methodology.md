# 3. Methodology

## 3.1. Experimental Overview

This study compares three unsupervised clustering algorithms on the NSCH dataset:

1. K-Means
2. Agglomerative Hierarchical Clustering using Ward linkage
3. Gaussian Mixture Models (GMM)

The full-feature experiment evaluates all three algorithms using the same 401-feature common subset. In the reduced-feature experiments, feature subsets selected by Mutual Information (MI), L1-regularized Logistic Regression (L1-LR), and Random Forest (RF) are used instead. For each selection method, subsets containing 10, 25, 50, and 100 features are evaluated. The number of clusters is varied from 2 to 10 in both experimental settings.

The experiments are conducted independently on five predefined training folds. This makes it possible to examine whether the internal clustering results remain relatively consistent across different training subsets.

## 3.2. K-Means Configuration

K-Means partitions observations into \(k\) clusters by minimizing the within-cluster sum of squared distances.

The following configuration is used:

- Number of clusters: \(k \in \{2,3,\ldots,10\}\)
- Number of initializations: 10
- Random state: 42

Using multiple initializations reduces the likelihood that the final solution depends heavily on an unfavorable initial centroid configuration.

## 3.3. Agglomerative Hierarchical Clustering Configuration

Agglomerative Hierarchical Clustering starts with individual observations and progressively merges clusters according to a linkage criterion.

This study uses Ward linkage with Euclidean distance.

- Number of clusters: \(k \in \{2,3,\ldots,10\}\)
- Linkage criterion: Ward
- Distance metric: Euclidean

Ward linkage minimizes the increase in within-cluster variance at each merging step.

## 3.4. Gaussian Mixture Model Configuration

Gaussian Mixture Models represent the data as a mixture of Gaussian probability distributions.

The following configuration is used:

- Number of components: \(k \in \{2,3,\ldots,10\}\)
- Covariance type: diagonal
- Number of initializations: 3
- Random state: 42
- Covariance regularization: \(10^{-5}\)

The diagonal covariance assumption reduces the number of covariance parameters and provides a more computationally manageable representation for the high-dimensional transformed dataset.

Each observation is assigned to the component with the highest posterior membership probability when a hard cluster assignment is required for evaluation and profiling.

## 3.5. Cluster Validation Metrics

The clustering solutions are evaluated using three common internal validation metrics.

**Silhouette Score:** Measures how well observations fit within their assigned clusters compared with neighboring clusters. Higher values indicate better separation and cohesion.

**Davies-Bouldin Index:** Measures the average similarity between clusters. Lower values indicate more compact and better-separated clusters.

**Calinski-Harabasz Index:** Compares between-cluster dispersion with within-cluster dispersion. Higher values generally indicate better-defined partitions.

Additional algorithm-specific criteria are also recorded:

- K-Means inertia is used to examine the elbow pattern.
- GMM AIC and BIC are used to assess the balance between model fit and complexity.

These metrics are interpreted collectively because different criteria emphasize different properties of cluster structure.

## 3.6. Cross-Algorithm Agreement

To examine whether different algorithms identify similar partitions, the Adjusted Rand Index (ARI) is calculated between pairs of algorithms using the same number of clusters.

ARI measures agreement between two clustering assignments while correcting for agreement expected by chance.

Its values are generally interpreted as follows:

- 1 indicates identical partitions.
- Values near 0 indicate agreement comparable to chance.
- Negative values indicate less agreement than expected by chance.

This analysis helps determine whether the identified structures are consistent across algorithmic approaches.

## 3.7. Cluster Profiling\n\nThe use of the target variable `flourishing_all4` differs between the full-feature and reduced-feature experiments. In the full-feature experiment, the target is excluded from the clustering feature matrix and is used only after clustering to describe flourishing rates across clusters.\n\nIn the reduced-feature experiments, MI, L1-LR, and RF feature selection procedures use the target labels from the corresponding training fold to rank or select features. The selected features are then passed to the clustering algorithms; the target variable itself is not directly included in the clustering feature matrix. Therefore, these reduced-feature experiments are target-guided rather than fully target-independent unsupervised analyses.\n\nFor candidate solutions, cluster sizes and flourishing rates are summarized across folds. Feature associations are also examined to characterize differences between clusters. These analyses are descriptive and do not establish causal relationships between individual features, cluster membership, or flourishing outcomes. The target-guided feature selection must be considered when interpreting differences in flourishing rates.\n\n## 3.8. Candidate Selection Strategy

Candidate solutions are compared using their internal validation metrics across the five training folds.

Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index are considered together rather than treating any single metric as definitive.

The selected candidate is interpreted cautiously, taking into account:

- Internal cluster quality.
- Consistency across folds.
- Agreement between clustering algorithms.
- Cluster sizes and outcome profiles.
- Interpretability of the features associated with cluster membership.

Because clustering algorithms may identify different partitions, the candidate selection process does not assume that one universally correct clustering solution exists.