# 2. Dataset Description and Preprocessing

## 2.1. Dataset Description

This study uses the National Survey of Children's Health (NSCH) dataset. The dataset contains information about children's health, family environments, household characteristics, and socioeconomic conditions.

After removing identical duplicate observations, the dataset contains **1,978 observations**. The original predictor matrix contains 618 variables before the common-feature selection procedure.

The target variable is `flourishing_all4`, which represents the flourishing outcome examined during post-clustering profiling. The respondent identifier, `child_id`, is also excluded from the predictor matrix because it does not represent a meaningful analytical feature.

The dataset includes both numerical and categorical variables. In the original predictor matrix, 18 variables are identified as numerical and 600 as categorical by the preprocessing pipeline.

## 2.2. Survey Structure and Missingness Analysis

The NSCH dataset includes multiple questionnaire forms. Depending on the survey form and routing rules, certain questions may not be applicable to all respondents.

To investigate this issue, feature availability was examined separately across survey forms. The analysis identified:

- 618 original predictor variables.
- 402 variables with at least 80% observed values in every survey form.
- 351 variables with at least 90% observed values in every survey form.
- 143 variables exhibiting strong form-dependent missingness patterns.

The initial clustering experiments using the broader feature set indicated that questionnaire structure and form-dependent missingness could strongly influence cluster assignments.

Therefore, the final clustering feature set was restricted to variables meeting the 80% availability criterion across all forms. The `FORMTYPE` variable was explicitly excluded from the clustering input.

After excluding `FORMTYPE`, the resulting common feature set contains **401 predictors**, consisting of 13 numerical and 388 categorical variables.

This strategy reduces the influence of survey-form-related missingness, although some residual differences in feature availability may remain.

## 2.3. Duplicate Variable Removal

The preprocessing pipeline uses the variable audit metadata to identify and remove variables that are exact duplicates of other variables.

Removing identical columns reduces redundant information and avoids giving duplicated measurements disproportionate influence during distance-based clustering.

The resulting feature representation is subsequently restricted to the common feature set described above.

## 2.4. Missing Value Imputation

Missing values are handled separately for numerical and categorical variables.

For numerical variables, missing values are imputed using the median of the corresponding training-fold feature.

For categorical variables, missing values are imputed using the most frequent category observed in the training fold.

The imputation parameters are estimated separately within each training fold. This prevents information from the held-out fold from influencing the preprocessing procedure.

## 2.5. Feature Scaling and Categorical Encoding

Numerical variables are standardized using `StandardScaler`. Standardization is important because variables measured on different scales can otherwise contribute disproportionately to distance calculations.

Categorical variables are transformed using one-hot encoding. The encoder uses the following configuration:

- `handle_unknown="infrequent_if_exist"`
- `drop="if_binary"`
- `min_frequency=10`

This configuration allows infrequent categories to be handled more robustly and avoids unnecessary duplication for binary categorical variables.

As with imputation, scaling and encoding are fitted using training-fold data only.

The resulting transformed feature matrices may have slightly different numbers of columns across folds because category frequencies and observed categories can vary between training partitions.

## 2.6. Cross-Validation Structure

The dataset is evaluated using five predefined folds.

For each iteration, four folds are used as the training partition and the remaining fold is held out. Clustering models and preprocessing transformations are fitted using only the training partition.

Internal clustering metrics are calculated on the training partition. The held-out fold is not used to fit preprocessing transformations or clustering models.

This design provides a consistent framework for examining the robustness of internal clustering results across different training subsets. It should not be interpreted as a supervised predictive evaluation or as a direct measurement of out-of-sample clustering performance.

## 2.7. Prevention of Target Leakage

The target variable `flourishing_all4` is never directly included in the clustering input matrices. In the full-feature experiment, it is not used during feature selection or clustering. In the reduced-feature experiments, MI, L1-LR, and RF use the target labels from the corresponding training fold to select predictors; the selected predictors, not the target itself, are passed to the clustering algorithms. These reduced-feature experiments are therefore target-guided rather than fully target-independent.

The respondent identifier `child_id` and survey form identifier `FORMTYPE` are also excluded.

The flourishing outcome is also used for post-clustering profiling. Because reduced-feature selection uses training-fold target labels, its cluster profiles must be interpreted with this target-guided design in mind.