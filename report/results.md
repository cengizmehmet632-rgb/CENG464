# 4. Results

## 4.1. Full-Feature Clustering Results

The full-feature experiment used 401 common features after excluding the survey form identifier (`FORMTYPE`), the target variable (`flourishing_all4`), and the child identifier. Age-related special codes were corrected before clustering: invalid age codes were converted to missing values, and corresponding missingness indicators were added.

Across the five folds, K-Means with two clusters achieved the strongest overall internal validation results among the evaluated full-feature configurations. Its mean Silhouette score was 0.0532 (SD = 0.0010), with a mean Davies–Bouldin index of 4.2793 (SD = 0.0308) and a mean Calinski–Harabasz index of 85.39 (SD = 1.10).

The Ward hierarchical clustering and Gaussian Mixture Model (GMM) configurations generally produced lower Silhouette scores. For k = 2, Ward achieved a mean Silhouette score of 0.0422, while GMM achieved 0.0346. The relatively low Silhouette values indicate weak separation between clusters in the full-feature representation.

The selected K-Means solution also showed little difference in flourishing rates between its clusters. The mean flourishing rates were approximately 45.82% and 46.54%, corresponding to a difference of only about 0.72 percentage points. These values are close to the overall target prevalence of 46.21%.

Feature association analysis indicated that the resulting clusters were primarily associated with socioeconomic and household-related variables, including poverty-related measures, insurance type, food assistance, and household expenses. These associations describe differences between clusters and should not be interpreted as causal relationships.

## 4.2. Reduced-Feature Clustering Results

The reduced-feature experiment evaluated three supervised feature selection methods: Mutual Information (MI), L1-regularized Logistic Regression (L1-LR), and Random Forest (RF). For each method, feature sets containing 10, 25, 50, and 100 variables were evaluated across five folds.

The strongest internal clustering result was obtained using the Random Forest feature set containing 25 variables with K-Means and k = 2. This configuration achieved a mean Silhouette score of 0.1835 (SD = 0.0025), a Davies–Bouldin index of 1.9523 (SD = 0.0118), and a Calinski–Harabasz index of 400.96 (SD = 4.46).

The best configurations for MI and L1-LR were also obtained with K-Means and k = 2, using 10 selected features. MI-10 achieved a mean Silhouette score of 0.1777, while L1-LR-10 achieved 0.1738.

In general, the internal validation scores decreased as the requested feature-set size increased. This suggests that smaller selected feature sets can produce more compact and separated cluster structures in this dataset. However, the results should be interpreted in light of the supervised nature of the feature selection procedures.

## 4.3. Flourishing Profiles of Reduced Clusters

Internal clustering quality and separation in the target variable did not produce identical conclusions.

For the Random Forest feature sets, RF-25 achieved the strongest internal validation scores, but its mean flourishing-rate difference between the two K-Means clusters was only 2.40 percentage points across the five folds.

In contrast, the L1-LR feature sets produced larger differences in flourishing rates. The mean absolute differences were:

- L1-LR-10: 20.51 percentage points.
- L1-LR-25: 20.40 percentage points.
- L1-LR-50: 21.03 percentage points.
- L1-LR-100: 16.28 percentage points.

The L1-LR configurations with 10, 25, and 50 features showed relatively consistent differences across folds. MI-based configurations also produced target-rate differences, but their fold-to-fold variability was generally higher.

These findings demonstrate that a configuration with the strongest geometric clustering metrics does not necessarily produce the greatest separation in the flourishing outcome.

Importantly, the flourishing rates were calculated after clustering for descriptive profiling. Nevertheless, because the reduced feature sets had originally been selected using the target variable, these differences cannot be interpreted as independent evidence of unsupervised discovery or predictive performance.

## 4.4. Comparison Between Full and Reduced Feature Sets

The age-corrected full-feature baseline achieved a mean Silhouette score of 0.0532 with 401 features. The best reduced configuration, RF-25, achieved 0.1835 with 25 features.

Although this represents a substantial improvement in internal cluster separation, the comparison is not a fully target-independent comparison: the reduced feature sets were selected using supervised methods that incorporated the flourishing target within each training fold.

Therefore, the results support the observation that supervised feature selection can produce more compact clustering structures with substantially fewer variables. They do not establish that the reduced clusters are inherently superior for discovering target-independent population subgroups.