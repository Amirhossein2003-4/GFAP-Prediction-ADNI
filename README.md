# GFAP Prediction in Alzheimer's Disease Using Plasma Biomarkers and Machine Learning

## Overview

This project investigates the prediction of plasma GFAP (Glial Fibrillary Acidic Protein), a biomarker associated with neurodegeneration and Alzheimer's disease, using plasma biomarkers, imaging-derived measures, and demographic variables from the ADNI dataset.

The objective was to compare multiple machine learning approaches and identify the most informative predictors of GFAP levels.
## Biological Background

Alzheimer's disease is characterized by the accumulation of amyloid-beta plaques, tau pathology, neurodegeneration, and neuroinflammation. Identifying accessible biomarkers that reflect these processes is a major goal of current Alzheimer's disease research.

GFAP (Glial Fibrillary Acidic Protein) is a marker of astrocyte activation and reactive gliosis. Elevated plasma GFAP levels have been associated with amyloid pathology, disease progression, and cognitive decline, making GFAP a promising biomarker for early disease detection and monitoring.

Several biological markers may contribute to GFAP variation:

* NfL (Neurofilament Light Chain) reflects axonal injury and neurodegeneration.
* pT217 is a tau phosphorylation biomarker strongly associated with Alzheimer's disease pathology.
* The Aβ42/Aβ40 ratio reflects amyloid-beta deposition and cerebral amyloidosis.
* Temporal Tau SUVR derived from PET imaging reflects regional tau burden in the brain.

Understanding how these biomarkers jointly predict GFAP levels may provide insight into the biological relationships among neurodegeneration, amyloid pathology, tau pathology, and astrocytic responses.

---

## Biological Interpretation of Results

The final Random Forest model identified NfL as the strongest predictor of plasma GFAP levels, followed by the Aβ42/Aβ40 ratio, pT217, and temporal tau burden.

This finding is biologically plausible because astrocytic activation often occurs alongside neuronal injury and neurodegenerative processes. The strong contribution of NfL suggests that GFAP levels may be closely linked to ongoing neuronal damage, while amyloid and tau biomarkers contribute additional information regarding Alzheimer's disease pathology.

Although this analysis does not establish causality, the results highlight meaningful associations between blood-based biomarkers and astrocytic activation in the ADNI cohort.

---

## Dataset

Source: ADNI (Alzheimer's Disease Neuroimaging Initiative)

The analysis included:

* Plasma biomarkers:

  * NfL (Neurofilament Light Chain)
  * pT217
  * Aβ42
  * Aβ40
  * Aβ42/Aβ40 ratio
  * pT217/Aβ42 ratio

* Imaging biomarkers:

  * Amyloid Centiloids
  * Temporal Tau SUVR

* Demographic variables:

  * Age
  * Sex
  * Education
  * Marital status
  * APOE carrier status

Target variable:

* GFAP_Q_plasma

---

## Data Processing

The workflow included:

* Stratified train/test split based on GFAP categories
* Missing value imputation
* Log transformation of skewed biomarkers
* Standardization of numerical variables
* One-hot encoding of categorical variables
* Feature selection based on linear regression coefficients

Train/Test Split:

* Training set: 480 samples
* Test set: 120 samples

---

## Candidate Biomarkers

Feature selection identified four major predictors:

1. NfL_Q_plasma
2. pT217_F_plasma
3. AB42_AB40_F_plasma
4. META_TEMPORAL_SUVR_tau

These variables were used for subsequent model development and optimization.

---

## Models Evaluated

### Linear Regression

10-Fold Cross Validation

* Mean RMSE: 69.95

### Decision Tree Regression

10-Fold Cross Validation

* Mean RMSE: 79.45

### Random Forest Regression

10-Fold Cross Validation

* Mean RMSE: 62.33

Random Forest achieved the best overall performance and was selected for hyperparameter optimization.

---

## Hyperparameter Optimization

Two approaches were evaluated:

* GridSearchCV
* RandomizedSearchCV

Best model:

* Random Forest Regressor
* n_estimators = 150
* min_samples_split = 3
* min_samples_leaf = 6

---

## Final Test Set Performance

Evaluation was performed once on the held-out test set after model selection.

| Metric | Value |
| ------ | ----: |
| R²     | 0.632 |
| RMSE   | 60.57 |
| MAE    | 39.54 |

---

## Feature Importance (Final Random Forest Model)

| Feature                | Importance |
| ---------------------- | ---------: |
| NfL_Q_plasma           |      0.489 |
| AB42_AB40_F_plasma     |      0.313 |
| pT217_F_plasma         |      0.129 |
| META_TEMPORAL_SUVR_tau |      0.070 |

NfL was the strongest predictor of plasma GFAP levels in this analysis.

---

## Technologies

* Python
* Pandas
* NumPy
* Scikit-learn

---

## Disclaimer

This project was developed for educational and machine learning practice purposes using ADNI-derived data and follows concepts presented in Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow by Aurélien Géron.

The goal was to practice building a complete machine learning workflow on a biomedical dataset rather than to develop a clinical prediction tool.
