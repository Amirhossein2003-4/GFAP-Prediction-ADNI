import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    mean_absolute_error
)

# =========================================================
# 1) Load data
# =========================================================

FILE_PATH = r"C:\Users\amir\the_dataset\merge\dataset_ML_ready.csv"

df = pd.read_csv(FILE_PATH)

important_cols = [
    'RID',
    'pT217_F_plasma',
    'AB42_F_plasma',
    'AB40_F_plasma',
    'AB42_AB40_F_plasma',
    'pT217_AB42_F_plasma',
    'NfL_Q_plasma',
    'GFAP_Q_plasma',
    'CENTILOIDS_amy',
    'META_TEMPORAL_SUVR_tau',
    'META_TEMPORAL_SUVR_tau_scaled',
    'PTGENDER_demo',
    'AGE_amy',
    'PTEDUCAT_demo',
    'PTMARRY_demo',
    'APOE_carrier'
]

# بررسی وجود ستون‌ها
missing_cols = set(important_cols) - set(df.columns)

if missing_cols:
    raise ValueError(
        f"Missing columns in dataset:\n{sorted(missing_cols)}"
    )

df1 = df[important_cols].copy()

# =========================================================
# 2) Stratified split based on GFAP bins
# =========================================================

# برای stratification نباید NaN داشته باشیم
df1 = df1.dropna(subset=["GFAP_Q_plasma"]).reset_index(drop=True)

df1["gfap_cat"] = pd.cut(
    df1["GFAP_Q_plasma"],
    bins=[-np.inf, 50, 100, 150, 200, 250, np.inf],
    labels=[1, 2, 3, 4, 5, 6]
)

split = StratifiedShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

for train_idx, test_idx in split.split(df1, df1["gfap_cat"]):

    strat_train_set = df1.iloc[train_idx].copy()
    strat_test_set = df1.iloc[test_idx].copy()

for dataset in (strat_train_set, strat_test_set):
    dataset.drop("gfap_cat", axis=1, inplace=True)

train_set = strat_train_set.reset_index(drop=True)
test_set = strat_test_set.reset_index(drop=True)

print(f"Train shape: {train_set.shape}")
print(f"Test shape : {test_set.shape}")

# =========================================================
# 3) Split X and y
# =========================================================

TARGET = "GFAP_Q_plasma"

y_train = train_set[TARGET].copy()
y_test = test_set[TARGET].copy()

X_train_raw = train_set.drop(columns=[TARGET])
X_test_raw = test_set.drop(columns=[TARGET])

# =========================================================
# 4) Custom Log Transformer
# =========================================================

class LogTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        for col in self.columns:

            s = pd.to_numeric(X[col], errors="coerce")

            # مقادیر منفی برای log معتبر نیستند
            s = s.where(s >= 0, np.nan)

            X[col] = np.log1p(s)

        return X

    def get_feature_names_out(self, input_features=None):

        if input_features is not None:
            return np.asarray(input_features, dtype=object)

        return np.asarray(self.columns, dtype=object)

# =========================================================
# 5) Feature groups
# =========================================================

log_cols = [
    'NfL_Q_plasma',
    'CENTILOIDS_amy',
    'META_TEMPORAL_SUVR_tau'
]

other_num_cols = [
    'pT217_F_plasma',
    'AB42_F_plasma',
    'AB40_F_plasma',
    'AB42_AB40_F_plasma',
    'pT217_AB42_F_plasma',
    'META_TEMPORAL_SUVR_tau_scaled',
    'AGE_amy',
    'PTEDUCAT_demo'
]

cat_cols = [
    'PTGENDER_demo',
    'PTMARRY_demo',
    'APOE_carrier'
]

# =========================================================
# 6) Pipelines
# =========================================================

log_pipeline = Pipeline([
    ('log', LogTransformer(columns=log_cols)),
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# سازگار با نسخه‌های مختلف sklearn
try:
    encoder = OneHotEncoder(
        handle_unknown='ignore',
        sparse_output=False
    )
except TypeError:
    encoder = OneHotEncoder(
        handle_unknown='ignore',
        sparse=False
    )

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', encoder)
])

full_pipeline = ColumnTransformer([
    ('log_num', log_pipeline, log_cols),
    ('other_num', num_pipeline, other_num_cols),
    ('cat', cat_pipeline, cat_cols)
])

# =========================================================
# 7) Preprocessing
# =========================================================

X_train_prepared = full_pipeline.fit_transform(X_train_raw)
X_test_prepared = full_pipeline.transform(X_test_raw)

print(f"\nX_train_prepared: {X_train_prepared.shape}")
print(f"X_test_prepared : {X_test_prepared.shape}")

feature_names = full_pipeline.get_feature_names_out()

# =========================================================
# 8) Full Linear Regression Model
# =========================================================

lin_reg = LinearRegression()

lin_reg.fit(
    X_train_prepared,
    y_train
)

y_pred_train = lin_reg.predict(X_train_prepared)
y_pred_test = lin_reg.predict(X_test_prepared)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred_test)
)

print("\n===== FULL MODEL =====")

print(
    f"Train R² : {r2_score(y_train, y_pred_train):.4f}"
)

print(
    f"Test  R² : {r2_score(y_test, y_pred_test):.4f}"
)

print(
    f"Test RMSE: {rmse:.4f}"
)

print(
    f"Test MAE : {mean_absolute_error(y_test, y_pred_test):.4f}"
)

# =========================================================
# 9) Coefficients
# =========================================================

coef_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": lin_reg.coef_
})

coef_df["abs_coef"] = (
    coef_df["coefficient"].abs()
)

coef_df = coef_df.sort_values(
    "abs_coef",
    ascending=False
).reset_index(drop=True)

print(
    "\n===== FEATURE IMPORTANCE ====="
)

print(
    coef_df[
        ["feature", "coefficient"]
    ].to_string(index=False)
)

# =========================================================
# Candidate Model (Top 4 Features)
# =========================================================

candidate_cols = [
    'NfL_Q_plasma',
    'pT217_F_plasma',
    'AB42_AB40_F_plasma',
    'META_TEMPORAL_SUVR_tau'
]

log_candidate_cols = [
    'NfL_Q_plasma',
    'META_TEMPORAL_SUVR_tau'
]

nonlog_candidate_cols = [
    'pT217_F_plasma',
    'AB42_AB40_F_plasma'
]

candidate_pipeline = ColumnTransformer([
    (
        'log_num',
        Pipeline([
            ('log', LogTransformer(columns=log_candidate_cols)),
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]),
        log_candidate_cols
    ),
    (
        'num',
        Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]),
        nonlog_candidate_cols
    )
])

X_train_cand = candidate_pipeline.fit_transform(X_train_raw)
X_test_cand = candidate_pipeline.transform(X_test_raw)

lin_reg_cand = LinearRegression()

lin_reg_cand.fit(
    X_train_cand,
    y_train
)

y_pred_train_cand = lin_reg_cand.predict(X_train_cand)
y_pred_test_cand = lin_reg_cand.predict(X_test_cand)

cand_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred_test_cand
    )
)

print("\n===== TOP 4 FEATURE MODEL =====")

print(
    f"Train R² : {r2_score(y_train, y_pred_train_cand):.4f}"
)

print(
    f"Test  R² : {r2_score(y_test, y_pred_test_cand):.4f}"
)

print(
    f"Test RMSE: {cand_rmse:.4f}"
)

print(
    f"Test MAE : {mean_absolute_error(y_test, y_pred_test_cand):.4f}"
)

cand_feature_names = (
    candidate_pipeline.get_feature_names_out()
)

coef_df_cand = pd.DataFrame({
    "feature": cand_feature_names,
    "coefficient": lin_reg_cand.coef_
})

coef_df_cand["abs_coef"] = (
    coef_df_cand["coefficient"].abs()
)

coef_df_cand = coef_df_cand.sort_values(
    "abs_coef",
    ascending=False
)

print("\n===== TOP 4 COEFFICIENTS =====")
print(
    coef_df_cand[
        ["feature", "coefficient"]
    ].to_string(index=False)
)
# =========================================================
# Ready for future models
# =========================================================

print("\nDataset ready for ML.")
