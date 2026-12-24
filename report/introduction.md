# 1. Introduction

The increasing availability of large-scale survey datasets provides opportunities to investigate complex patterns in child and family well-being. However, traditional analyses often focus on predefined outcomes and may overlook underlying structures among respondents. Unsupervised learning techniques, particularly clustering, offer an alternative approach by identifying groups of observations based on similarities in their characteristics.

This study investigates the application of clustering algorithms to the National Survey of Children's Health (NSCH) dataset. The dataset contains information about children's health, family characteristics, household conditions, and socioeconomic circumstances. Its diverse variables provide an opportunity to explore whether observations can be organized into relatively homogeneous groups.

The primary objective of this study is to compare three clustering algorithms: K-Means, Agglomerative Hierarchical Clustering using Ward linkage, and Gaussian Mixture Models (GMM). These algorithms represent different clustering strategies, allowing the study to examine how algorithmic assumptions influence the resulting partitions.

A key methodological consideration is the structure of the survey data. Different questionnaire forms and routing rules may introduce systematic missingness across variables. Such patterns can cause clustering algorithms to identify differences in questionnaire structure rather than meaningful similarities between respondents. To reduce this risk, the study examines feature availability across survey forms and uses a common subset of features. The survey form identifier is excluded from the clustering input.

The clustering process is conducted without using the target outcome, `flourishing_all4`, as an input feature. This separation is important because the purpose of the analysis is to discover structures independently of the outcome being investigated. After clustering, the flourishing outcome is used only to profile and interpret the resulting groups.

The study also investigates the stability and consistency of clustering results across predefined folds and compares the agreement between different algorithms. Internal validation metrics are used to evaluate cluster compactness and separation.

The main research question is:

**Can smaller and interpretable feature sets achieve results comparable to those obtained using all features?**

To support this question, the project examines clustering performance under different feature representations and evaluates whether reducing the number of input variables preserves useful clustering structure.

By combining algorithm comparison, internal validation, feature-set analysis, and post-clustering profiling, this study aims to provide a systematic assessment of clustering on a complex survey dataset.