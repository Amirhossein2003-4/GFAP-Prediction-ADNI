# GFAP Prediction from Alzheimer's Disease Biomarkers

A machine learning workflow for predicting plasma GFAP levels using Alzheimer's disease biomarkers from the ADNI dataset.

## Overview

This project investigates the relationship between plasma GFAP and several biomarkers associated with Alzheimer's disease pathology, including:

* Plasma pTau217
* Plasma NfL
* Plasma Aβ42/Aβ40 ratio
* Tau PET measurements
* Amyloid PET Centiloids
* Demographic variables

The workflow includes:

* Data validation
* Stratified train-test splitting
* Missing value imputation
* Log transformation of skewed biomarkers
* Feature scaling
* One-hot encoding of categorical variables
* Linear regression modeling
* Feature importance analysis

## Dataset

The analysis was performed using processed ADNI-derived biomarker data.

The dataset is not included in this repository due to data-sharing restrictions.

Required columns:

* RID
* pT217_F_plasma
* AB42_F_plasma
* AB40_F_plasma
* AB42_AB40_F_plasma
* pT217_AB42_F_plasma
* NfL_Q_plasma
* GFAP_Q_plasma
* CENTILOIDS_amy
* META_TEMPORAL_SUVR_tau
* META_TEMPORAL_SUVR_tau_scaled
* PTGENDER_demo
* AGE_amy
* PTEDUCAT_demo
* PTMARRY_demo
* APOE_carrier

## Methods

### Data Preprocessing

* Stratified train-test split based on GFAP categories
* Median imputation for numerical variables
* Most-frequent imputation for categorical variables
* Log1p transformation for skewed biomarkers
* Standardization of numerical features
* One-hot encoding of categorical variables

### Models

#### Full Model

Uses all available biomarkers and demographic variables.

#### Reduced Model

Uses the four strongest predictors identified from the full model:

* NfL_Q_plasma
* pT217_F_plasma
* AB42_AB40_F_plasma
* META_TEMPORAL_SUVR_tau

## Results

### Full Model

* Train R² = 0.491
* Test R² = 0.558
* Test RMSE = 66.39
* Test MAE = 46.72

### Reduced Model (Top 4 Features)

* Train R² = 0.466
* Test R² = 0.530
* Test RMSE = 68.51
* Test MAE = 47.70

The reduced model retained approximately 95% of the predictive performance of the full model while using substantially fewer variables.

## Future Work

* Ridge Regression
* Lasso Regression
* Random Forest Regression
* XGBoost Regression
* Cross-validation
* External validation on independent cohorts

## Author

Amirhossein
amirhossein070905@gmail.com
tell : @itsamirhosseingadimi
Medical Student | Machine Learning Enthusiast
