# 6. Discussion

The experiments provide evidence that feature selection has a substantial effect on the clustering structure of the NSCH dataset. The full common-feature representation produced relatively weak cluster separation, whereas several reduced feature sets achieved higher Silhouette scores and lower Davies–Bouldin indices.

The strongest geometric result was obtained with RF-25. Its low standard deviations across folds indicate that its internal validation scores were relatively stable under the selected fold partitions. However, the flourishing-rate difference between its two clusters was small. This distinction is important because internal clustering metrics evaluate geometric properties of the feature space rather than the relationship between clusters and a particular outcome.

L1-LR-based feature sets produced a different pattern. Their clusters showed considerably larger flourishing-rate differences, particularly for feature sets containing 10 to 50 variables. Since L1-LR selected features using the flourishing target, this outcome is consistent with the design of the experiment. It should not be interpreted as evidence that an entirely unsupervised clustering procedure independently discovered groups with substantially different flourishing outcomes.

The full-feature experiment also revealed that socioeconomic and household-related variables were strongly associated with cluster membership. This suggests that the observed cluster structure may reflect differences in socioeconomic circumstances rather than distinct flourishing profiles. Further investigation would be required to establish the substantive meaning of these groups.

The correction of special age codes resulted in only minor changes to the full-feature clustering results. The best K-Means Silhouette score changed from approximately 0.0540 in the original age-code experiment to 0.0532 after correction. This indicates that the overall full-feature clustering conclusions were not materially affected by the age-code correction.

Finally, the differences between K-Means, Ward hierarchical clustering, and GMM indicate that cluster assignments depend partly on the selected algorithm. Agreement between algorithms was not consistently high, so the resulting partitions should not be treated as a single definitive grouping of the population.