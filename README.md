# GFAP Prediction from Alzheimer's Disease Biomarkers

A machine learning project investigating the prediction of plasma GFAP levels using Alzheimer's disease biomarkers derived from ADNI-based data.

## Project Overview

Glial Fibrillary Acidic Protein (GFAP) is an emerging biomarker associated with astrocyte activation and neurodegeneration. This project evaluates the ability of several Alzheimer's disease biomarkers to predict plasma GFAP levels using multiple machine learning approaches.

The workflow includes:

* Data validation and preprocessing
* Stratified train-test splitting
* Missing value imputation
* Log transformation of skewed biomarkers
* Feature scaling and encoding
* Linear Regression
* Decision Tree Regression
* Random Forest Regression
* Cross-validation analysis

## Dataset

The analysis was performed on a processed dataset containing 600 participants and the following biomarker categories:

### Plasma Biomarkers

* pT217
* NfL
* GFAP
* Aβ42
* Aβ40
* Aβ42/Aβ40 ratio
* pT217/Aβ42 ratio

### Imaging Biomarkers

* Amyloid PET (Centiloids)
* Tau PET (Meta Temporal SUVR)

### Demographic Variables

* Age
* Sex
* Education
* Marital Status
* APOE Carrier Status

The dataset is not included in this repository due to data access restrictions.

## Data Processing

The preprocessing pipeline includes:

* Stratified train-test split (80/20)
* Median imputation for numerical features
* Most-frequent imputation for categorical variables
* Log1p transformation for skewed biomarkers
* Standardization using StandardScaler
* One-Hot Encoding for categorical variables

## Feature Selection

Linear regression coefficient analysis identified four dominant predictors of GFAP:

1. NfL_Q_plasma
2. pT217_F_plasma
3. AB42_AB40_F_plasma
4. META_TEMPORAL_SUVR_tau

A reduced model was subsequently constructed using only these four biomarkers.

## Results

### Full Linear Regression Model

All biomarkers and demographic variables included.

| Metric    | Value |
| --------- | ----: |
| Train R²  | 0.491 |
| Test R²   | 0.558 |
| Test RMSE | 66.39 |
| Test MAE  | 46.72 |

### Reduced Linear Regression Model (Top 4 Features)

Only the four strongest predictors included.

| Metric    | Value |
| --------- | ----: |
| Train R²  | 0.466 |
| Test R²   | 0.530 |
| Test RMSE | 68.51 |
| Test MAE  | 47.70 |

The reduced model retained most of the predictive performance while using substantially fewer variables.

### Decision Tree Regression

| Metric    | Value |
| --------- | ----: |
| Train R²  | 1.000 |
| Test R²   | 0.345 |
| Test RMSE | 80.84 |
| Test MAE  | 46.13 |

Cross-validation confirmed severe overfitting. The model memorized the training data but generalized poorly to unseen samples.

### Random Forest Regression

Using only the four selected biomarkers:

* NfL_Q_plasma
* pT217_F_plasma
* AB42_AB40_F_plasma
* META_TEMPORAL_SUVR_tau

| Metric    | Value |
| --------- | ----: |
| Train R²  | 0.942 |
| Test R²   | 0.659 |
| Test RMSE | 58.36 |
| Test MAE  | 36.08 |

### Random Forest Cross-Validation

| Metric             | Value |
| ------------------ | ----: |
| Mean RMSE          | 62.33 |
| Standard Deviation | 12.86 |

Random Forest achieved the strongest predictive performance among all evaluated models, outperforming both full and reduced linear regression models while maintaining reasonable generalization.

## Key Findings

* NfL was the strongest predictor of plasma GFAP.
* A small set of four biomarkers captured most of the predictive signal.
* Decision Trees severely overfit the dataset.
* Random Forest substantially improved prediction accuracy.
* Non-linear relationships appear to exist between GFAP and Alzheimer's disease biomarkers.

## Future Work

* Hyperparameter optimization
* Randomized Search / Grid Search
* Feature importance analysis
* Gradient Boosting
* XGBoost
* SHAP explainability
* External validation on independent cohorts

## Author

Amirhossein
amirhossein070905@gmail.com
tell : @itsamirhosseingadimi
Medical Student | Machine Learning Enthusiast
First public machine learning project combining neurodegenerative biomarkers and predictive modeling.
