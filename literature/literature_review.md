# Literature Review: Clustering Methods and Evaluation

## 1. Introduction to Clustering

Clustering is an unsupervised learning task that aims to organize observations into groups based on similarities in their feature representations. Unlike supervised classification, clustering does not require predefined class labels during model construction. Instead, it attempts to identify patterns and structures inherent in the data.

Clustering is particularly useful in exploratory data analysis because it can reveal groups that may not be apparent through individual feature analysis. However, the resulting clusters depend on the selected algorithm, distance measure, preprocessing strategy, and model parameters. Therefore, clustering results should be evaluated using multiple criteria rather than relying on a single metric.

## 2. K-Means Clustering

K-Means is a partition-based clustering algorithm that divides observations into a predefined number of clusters. Each cluster is represented by its centroid, calculated as the mean of the observations assigned to that cluster.

The algorithm iteratively assigns each observation to its nearest centroid and updates the centroids until convergence. Its objective is to minimize the within-cluster sum of squared distances:

\[
J = \sum_{j=1}^{k}\sum_{x_i \in C_j}
\|x_i-\mu_j\|^2
\]

where \(k\) represents the number of clusters, \(C_j\) is the set of observations in cluster \(j\), and \(\mu_j\) is its centroid.

MacQueen (1967) introduced the K-Means approach as a method for classification and analysis of multivariate observations.

K-Means is computationally efficient and relatively straightforward to interpret. However, it is sensitive to feature scaling, initialization, and the choice of \(k\). It also tends to favor compact, approximately spherical clusters and may be less suitable for datasets containing clusters with irregular shapes or substantially different densities.

In this study, K-Means is evaluated for cluster counts ranging from 2 to 10. Multiple initializations are used to reduce sensitivity to random centroid initialization.

## 3. Agglomerative Hierarchical Clustering

Agglomerative hierarchical clustering is a bottom-up approach in which each observation initially forms its own cluster. At each iteration, the algorithm merges the two clusters that are closest according to a selected linkage criterion. This process continues until the desired number of clusters is reached.

Ward's linkage method selects merges that produce the smallest increase in within-cluster variance. Ward (1963) introduced this approach as a hierarchical grouping procedure based on the optimization of an objective function.

Ward's method is particularly useful when the objective is to obtain relatively compact and homogeneous clusters. However, it can be computationally expensive for large datasets and is sensitive to the distance representation and feature scaling.

In this study, Agglomerative Hierarchical Clustering is implemented with Ward linkage and Euclidean distance. The number of clusters is evaluated from 2 to 10.

## 4. Gaussian Mixture Models

Gaussian Mixture Models (GMMs) are probabilistic models that represent the data distribution as a weighted combination of Gaussian distributions.

The probability density of an observation \(x\) can be expressed as:

\[
p(x)=\sum_{j=1}^{k}\pi_j
\mathcal{N}(x\mid\mu_j,\Sigma_j)
\]

where \(\pi_j\) is the mixing coefficient of component \(j\), and \(\mu_j\) and \(\Sigma_j\) represent its mean vector and covariance matrix.

Unlike K-Means, which assigns each observation to one cluster based on its nearest centroid, GMMs provide probabilistic membership estimates. This allows observations to have different degrees of membership in different clusters.

Fraley and Raftery (2002) discuss model-based clustering through finite mixture models and their applications.

GMMs are flexible because they can represent clusters with different distributions and overlapping boundaries. Nevertheless, their performance depends on the selected covariance structure, initialization, and number of mixture components. Model selection criteria such as the Bayesian Information Criterion (BIC) and Akaike Information Criterion (AIC) can support the selection of mixture models.

This study uses diagonal covariance matrices and evaluates component counts from 2 to 10.

## 5. Internal Cluster Validation Metrics

Since clustering is an unsupervised task, evaluating cluster quality requires measures that do not depend on known class labels. Internal validation metrics assess the compactness of clusters and the separation between them.

### 5.1 Silhouette Score

The Silhouette Score measures how similar an observation is to its own cluster compared with other clusters.

For an observation \(i\):

\[
s(i)=\frac{b(i)-a(i)}
{\max(a(i),b(i))}
\]

where \(a(i)\) is the average distance to observations in the same cluster and \(b(i)\) is the lowest average distance to observations in another cluster.

Values range from -1 to 1. Higher values generally indicate better-defined clusters, while values near zero suggest overlapping clusters.

Rousseeuw (1987) introduced the silhouette method as a graphical and numerical aid for interpreting and validating cluster analysis.

### 5.2 Davies-Bouldin Index

The Davies-Bouldin Index evaluates the average similarity between each cluster and its most similar neighboring cluster. It considers both within-cluster dispersion and between-cluster separation.

Lower values generally indicate more compact and better-separated clusters.

Davies and Bouldin (1979) proposed this index as a measure of cluster separation.

### 5.3 Calinski-Harabasz Index

The Calinski-Harabasz Index compares between-cluster dispersion with within-cluster dispersion:

\[
CH = \frac{B_k/(k-1)}
{W_k/(n-k)}
\]

where \(B_k\) represents between-cluster dispersion, \(W_k\) represents within-cluster dispersion, \(n\) is the number of observations, and \(k\) is the number of clusters.

Higher values generally indicate more distinct clusters.

Caliński and Harabasz (1974) introduced this criterion as part of a dendrite-based approach to cluster analysis.

### 5.4 Additional Model-Specific Criteria

In addition to the common internal validation metrics, this study uses model-specific criteria:

- **Inertia:** Measures the within-cluster sum of squared distances for K-Means. It is useful for examining the elbow pattern as the number of clusters increases.
- **AIC and BIC:** Information criteria used to evaluate Gaussian mixture models while accounting for model complexity. Lower values indicate a preferable balance between model fit and complexity under the respective criterion.

No single metric is sufficient to establish the quality or practical meaning of a clustering solution. Results should be interpreted collectively.

## 6. Missing Data and Survey Structure

Missing data can substantially affect clustering because distance-based and probabilistic algorithms operate on numerical feature representations. Imputation and categorical encoding are therefore important preprocessing decisions.

Survey datasets introduce an additional challenge: some missing values may be structural rather than caused by respondent nonresponse. For example, questionnaire routing may cause certain questions to be presented only to respondents in specific survey forms or eligibility groups.

If these structural patterns are not considered, clustering algorithms may group observations according to questionnaire design rather than meaningful similarities between respondents.

Consequently, this study examines feature availability across survey forms and uses a common feature subset to reduce the influence of form-dependent missingness. The survey form identifier itself is excluded from the clustering feature matrix.

This approach reduces one important source of artificial separation, although it does not guarantee that all remaining features are completely independent of survey design.

## 7. Research Motivation

This study compares three different clustering approaches—K-Means, Agglomerative Hierarchical Clustering, and Gaussian Mixture Models—on the NSCH dataset.

The comparison is motivated by the fact that these algorithms rely on different assumptions and optimization strategies. K-Means focuses on minimizing within-cluster squared distances, Ward's method builds a hierarchy through variance-minimizing merges, and GMMs model observations through probabilistic mixture distributions.

The study evaluates multiple cluster counts and uses internal validation metrics to compare the resulting partitions. It also examines agreement between algorithms and profiles the resulting clusters using the flourishing outcome after clustering.

Importantly, the flourishing outcome is excluded from the clustering feature matrix. It is used only for post-clustering interpretation.

The objective is not to assume that the dataset contains naturally distinct flourishing groups, but to investigate whether meaningful and reproducible structure can be identified without using the outcome as an input.

## References

Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27. https://doi.org/10.1080/03610927408827101

Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227. https://doi.org/10.1109/TPAMI.1979.4766909

Fraley, C., & Raftery, A. E. (2002). Model-based clustering, discriminant analysis, and density estimation. *Journal of the American Statistical Association*, 97(458), 611–631. https://doi.org/10.1198/016214502760047131

MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. In *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability* (Vol. 1, pp. 281–297).

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7

Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, 58(301), 236–244. https://doi.org/10.1080/01621459.1963.10500845