# 3. Methodology

## 3.1. Experimental Overview

This study compares three unsupervised clustering algorithms on the NSCH dataset:

1. K-Means
2. Agglomerative Hierarchical Clustering using Ward linkage
3. Gaussian Mixture Models (GMM)

All algorithms are evaluated using the same 401-feature common subset. The number of clusters is varied from 2 to 10 to examine how the selected cluster count affects the resulting partitions.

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

## 3.7. Cluster Profiling

After clustering, the target variable `flourishing_all4` is used to examine the distribution of flourishing outcomes across clusters.

The target is not included in the clustering feature matrix. It is used only during post-clustering analysis.

For the selected candidate solution, cluster sizes and flourishing rates are summarized across folds. Feature associations are also examined to characterize the differences between clusters.

These analyses are descriptive. They do not establish causal relationships between individual features and cluster membership or flourishing outcomes.

## 3.8. Candidate Selection Strategy

Candidate solutions are compared using their internal validation metrics across the five training folds.

Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index are considered together rather than treating any single metric as definitive.

The selected candidate is interpreted cautiously, taking into account:

- Internal cluster quality.
- Consistency across folds.
- Agreement between clustering algorithms.
- Cluster sizes and outcome profiles.
- Interpretability of the features associated with cluster membership.

Because clustering algorithms may identify different partitions, the candidate selection process does not assume that one universally correct clustering solution exists.