# 7. Conclusion

This study investigated whether smaller feature sets could produce clustering results comparable to or better than those obtained using a larger common-feature representation of the NSCH dataset.

The full-feature experiment produced weak cluster separation, with a best mean Silhouette score of approximately 0.0532. Reduced feature sets generally achieved stronger internal validation results. The best configuration was Random Forest feature selection with 25 variables followed by K-Means clustering with two clusters, achieving a mean Silhouette score of 0.1835.

However, the strongest internal clustering configuration did not produce the largest difference in flourishing rates. L1-LR-based feature sets showed substantially greater flourishing-rate differences, but this result must be interpreted cautiously because the feature selection process used the target variable.

Overall, the findings suggest that smaller feature sets can improve the geometric quality of clustering in this dataset. At the same time, internal clustering quality, target-related separation, and substantive interpretability represent different evaluation dimensions.

The study therefore concludes that reduced feature sets can provide more compact cluster structures, but claims about meaningful flourishing subgroups require additional validation using target-independent feature selection, independent evaluation data, and domain-informed interpretation.