# 5. Limitations

Several limitations should be considered when interpreting the clustering results.

## 5.1. Weak Cluster Separation

The internal validation results indicate relatively low Silhouette Scores across the evaluated algorithms. Even the best-performing candidate, K-Means with two clusters, achieves a mean Silhouette Score of approximately 0.054 across the five folds.

This suggests that the identified clusters are not strongly separated. Therefore, the results should not be interpreted as evidence of clearly distinct population groups.

## 5.2. Sensitivity to the Clustering Algorithm

The Adjusted Rand Index comparisons reveal that different algorithms do not consistently produce identical cluster assignments.

Although K-Means and Ward clustering show moderate agreement for some configurations, agreement involving Gaussian Mixture Models is generally low.

This indicates that the discovered structure depends partly on the assumptions and mechanisms of the selected clustering algorithm.

## 5.3. Survey-Related Missingness

The NSCH dataset contains multiple questionnaire forms, and some variables are only collected from specific respondent groups.

Although the study restricts clustering to features with relatively high availability across all survey forms and excludes `FORMTYPE`, residual differences in missingness and questionnaire structure may still influence the results.

The common-feature selection procedure reduces this issue but cannot guarantee complete form invariance.

## 5.4. High-Dimensional Feature Representation

The transformed feature matrices contain more than one thousand dimensions due to one-hot encoding.

High-dimensional representations can make distance calculations less informative and may reduce the effectiveness of distance-based clustering algorithms.

This limitation is particularly relevant when interpreting K-Means and Ward clustering results.

## 5.5. Internal Validation Does Not Establish Generalization

The five-fold experimental design evaluates clustering solutions on separate training subsets and examines the consistency of internal validation metrics.

However, the internal metrics are calculated on the same training partitions used to fit the clustering models. Consequently, these results do not directly measure the ability of a fitted model to assign meaningful clusters to unseen observations.

Furthermore, the study does not establish that the identified clusters represent stable or naturally occurring population categories.

## 5.6. Descriptive Nature of Cluster Profiles

The flourishing outcome and feature associations are examined after cluster assignments have been obtained.

These analyses are descriptive and do not establish causal relationships. Similar flourishing rates across clusters also suggest that the selected clustering solution should not be interpreted as a strong segmentation of children according to flourishing status.

Overall, the findings should be viewed as an exploratory analysis of structure in a high-dimensional survey dataset rather than as definitive evidence of distinct population subgroups.