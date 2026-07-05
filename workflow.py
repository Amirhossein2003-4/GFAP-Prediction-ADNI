"""
GFAP Plasma Level Prediction Pipeline
======================================

This script builds and evaluates several regression models to predict
plasma GFAP levels (GFAP_Q_plasma) from a set of AD-related biomarkers
and demographic features (ADNI-derived dataset).

Pipeline steps:
    1. Load and validate the dataset
    2. Perform a stratified train/test split based on GFAP bins
    3. Preprocess features (log-transform, imputation, scaling, encoding)
    4. Train and evaluate a full-feature Linear Regression model
    5. Train and evaluate a reduced "top-4 feature" candidate model
    6. Train and evaluate Decision Tree and Random Forest models
    7. Report cross-validated RMSE for tree-based models
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# =========================================================
# Configuration
# =========================================================

FILE_PATH = r"C:\Users\amir\the_dataset\merge\dataset_ML_ready.csv"
TARGET = "GFAP_Q_plasma"

IMPORTANT_COLS = [
    "RID",
    "pT217_F_plasma",
    "AB42_F_plasma",
    "AB40_F_plasma",
    "AB42_AB40_F_plasma",
    "pT217_AB42_F_plasma",
    "NfL_Q_plasma",
    "GFAP_Q_plasma",
    "CENTILOIDS_amy",
    "META_TEMPORAL_SUVR_tau",
    "META_TEMPORAL_SUVR_tau_scaled",
    "PTGENDER_demo",
    "AGE_amy",
    "PTEDUCAT_demo",
    "PTMARRY_demo",
    "APOE_carrier",
]

# Bin edges used only to create a stratification variable for the split
GFAP_STRATIFICATION_BINS = [-np.inf, 50, 100, 150, 200, 250, np.inf]
GFAP_STRATIFICATION_LABELS = [1, 2, 3, 4, 5, 6]

# Feature groups for the full model
LOG_COLS = [
    "NfL_Q_plasma",
    "CENTILOIDS_amy",
    "META_TEMPORAL_SUVR_tau",
]

OTHER_NUM_COLS = [
    "pT217_F_plasma",
    "AB42_F_plasma",
    "AB40_F_plasma",
    "AB42_AB40_F_plasma",
    "pT217_AB42_F_plasma",
    "META_TEMPORAL_SUVR_tau_scaled",
    "AGE_amy",
    "PTEDUCAT_demo",
]

CAT_COLS = [
    "PTGENDER_demo",
    "PTMARRY_demo",
    "APOE_carrier",
]

# Feature groups for the reduced "top-4 feature" candidate model
LOG_CANDIDATE_COLS = ["NfL_Q_plasma", "META_TEMPORAL_SUVR_tau"]
NONLOG_CANDIDATE_COLS = ["pT217_F_plasma", "AB42_AB40_F_plasma"]


# =========================================================
# Custom transformer
# =========================================================

class LogTransformer(BaseEstimator, TransformerMixin):
    """Apply a log1p transform to the specified columns.

    Non-numeric values are coerced to NaN, and negative values (which are
    invalid for a log transform) are also replaced with NaN before the
    transform is applied.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        for col in self.columns:
            series = pd.to_numeric(X[col], errors="coerce")
            series = series.where(series >= 0, np.nan)
            X[col] = np.log1p(series)

        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(self.columns, dtype=object)


# =========================================================
# Helper functions
# =========================================================

def load_dataset(file_path: str, columns: list) -> pd.DataFrame:
    """Load the dataset and validate that all required columns are present."""
    df = pd.read_csv(file_path)

    missing_cols = set(columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in dataset:\n{sorted(missing_cols)}")

    return df[columns].copy()


def stratified_split(df: pd.DataFrame, target_col: str, test_size: float = 0.20,
                      random_state: int = 42):
    """Perform a stratified train/test split based on binned target values.

    Stratification ensures both splits have a similar distribution of
    GFAP values, which is important given the skewed nature of biomarker data.
    """
    # Stratification requires no missing values in the target column
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    df["gfap_cat"] = pd.cut(
        df[target_col],
        bins=GFAP_STRATIFICATION_BINS,
        labels=GFAP_STRATIFICATION_LABELS,
    )

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )

    for train_idx, test_idx in splitter.split(df, df["gfap_cat"]):
        train_set = df.iloc[train_idx].copy()
        test_set = df.iloc[test_idx].copy()

    train_set = train_set.drop(columns=["gfap_cat"]).reset_index(drop=True)
    test_set = test_set.drop(columns=["gfap_cat"]).reset_index(drop=True)

    return train_set, test_set


def build_ohe() -> OneHotEncoder:
    """Build a OneHotEncoder compatible with both old and new sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name: str):
    """Fit-independent evaluation helper: prints train/test metrics."""
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

    print(f"\n===== {model_name} =====")
    print(f"Train R² : {r2_score(y_train, y_pred_train):.4f}")
    print(f"Test  R² : {r2_score(y_test, y_pred_test):.4f}")
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test MAE : {mean_absolute_error(y_test, y_pred_test):.4f}")

    return y_pred_train, y_pred_test, rmse


def print_feature_importance(feature_names, coefficients, title: str):
    """Print model coefficients sorted by absolute magnitude."""
    coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
    coef_df["abs_coef"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False).reset_index(drop=True)

    print(f"\n===== {title} =====")
    print(coef_df[["feature", "coefficient"]].to_string(index=False))


# =========================================================
# Main pipeline
# =========================================================

def main():
    # ---------------------------------------------------
    # 1) Load data
    # ---------------------------------------------------
    df = load_dataset(FILE_PATH, IMPORTANT_COLS)

    # ---------------------------------------------------
    # 2) Stratified train/test split
    # ---------------------------------------------------
    train_set, test_set = stratified_split(df, TARGET)

    print(f"Train shape: {train_set.shape}")
    print(f"Test shape : {test_set.shape}")

    # ---------------------------------------------------
    # 3) Split features and target
    # ---------------------------------------------------
    y_train = train_set[TARGET].copy()
    y_test = test_set[TARGET].copy()

    X_train_raw = train_set.drop(columns=[TARGET])
    X_test_raw = test_set.drop(columns=[TARGET])

    # ---------------------------------------------------
    # 4) Preprocessing pipelines (full feature set)
    # ---------------------------------------------------
    log_pipeline = Pipeline([
        ("log", LogTransformer(columns=LOG_COLS)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", build_ohe()),
    ])

    full_pipeline = ColumnTransformer([
        ("log_num", log_pipeline, LOG_COLS),
        ("other_num", num_pipeline, OTHER_NUM_COLS),
        ("cat", cat_pipeline, CAT_COLS),
    ])

    X_train_prepared = full_pipeline.fit_transform(X_train_raw)
    X_test_prepared = full_pipeline.transform(X_test_raw)

    print(f"\nX_train_prepared: {X_train_prepared.shape}")
    print(f"X_test_prepared : {X_test_prepared.shape}")

    feature_names = full_pipeline.get_feature_names_out()

    # ---------------------------------------------------
    # 5) Full Linear Regression model
    # ---------------------------------------------------
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_prepared, y_train)

    evaluate_model(
        lin_reg, X_train_prepared, y_train, X_test_prepared, y_test,
        model_name="FULL MODEL",
    )

    print_feature_importance(
        feature_names, lin_reg.coef_, title="FEATURE IMPORTANCE"
    )

    # ---------------------------------------------------
    # 6) Candidate model (top 4 features)
    # ---------------------------------------------------
    candidate_pipeline = ColumnTransformer([
        (
            "log_num",
            Pipeline([
                ("log", LogTransformer(columns=LOG_CANDIDATE_COLS)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            LOG_CANDIDATE_COLS,
        ),
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            NONLOG_CANDIDATE_COLS,
        ),
    ])

    X_train_cand = candidate_pipeline.fit_transform(X_train_raw)
    X_test_cand = candidate_pipeline.transform(X_test_raw)

    lin_reg_cand = LinearRegression()
    lin_reg_cand.fit(X_train_cand, y_train)

    evaluate_model(
        lin_reg_cand, X_train_cand, y_train, X_test_cand, y_test,
        model_name="TOP 4 FEATURE MODEL",
    )

    cand_feature_names = candidate_pipeline.get_feature_names_out()
    print_feature_importance(
        cand_feature_names, lin_reg_cand.coef_, title="TOP 4 COEFFICIENTS"
    )

    print("\nDataset ready for ML.")

    # ---------------------------------------------------
    # 7) Decision Tree model (candidate features)
    # ---------------------------------------------------
    tree_reg_cand = DecisionTreeRegressor(random_state=42)
    tree_reg_cand.fit(X_train_cand, y_train)

    evaluate_model(
        tree_reg_cand, X_train_cand, y_train, X_test_cand, y_test,
        model_name="DECISION TREE MODEL",
    )

    tree_scores = cross_val_score(
        tree_reg_cand, X_train_cand, y_train,
        scoring="neg_mean_squared_error", cv=10,
    )
    tree_rmse_scores = np.sqrt(-tree_scores)

    print("\n===== DECISION TREE CROSS VALIDATION =====")
    print("RMSE Scores:", tree_rmse_scores)
    print("Mean RMSE:", tree_rmse_scores.mean())
    print("Standard deviation:", tree_rmse_scores.std())

    # ---------------------------------------------------
    # 8) Random Forest model (candidate features)
    # ---------------------------------------------------
    rf_reg_cand = RandomForestRegressor(
        n_estimators=200, random_state=42, n_jobs=-1
    )
    rf_reg_cand.fit(X_train_cand, y_train)

    evaluate_model(
        rf_reg_cand, X_train_cand, y_train, X_test_cand, y_test,
        model_name="RANDOM FOREST MODEL",
    )

    rf_scores = cross_val_score(
        rf_reg_cand, X_train_cand, y_train,
        scoring="neg_mean_squared_error", cv=10, n_jobs=-1,
    )
    rf_rmse_scores = np.sqrt(-rf_scores)

    print("\n===== RANDOM FOREST CROSS VALIDATION =====")
    print("RMSE Scores:", rf_rmse_scores)
    print("Mean RMSE:", rf_rmse_scores.mean())
    print("Standard deviation:", rf_rmse_scores.std())


if __name__ == "__main__":
    main()
