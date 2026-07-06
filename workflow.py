import pandas as pd
import numpy as np

from sklearn.model_selection import (
    StratifiedShuffleSplit,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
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

missing_cols = set(important_cols) - set(df.columns)
if missing_cols:
    raise ValueError(f"Missing columns in dataset:\n{sorted(missing_cols)}")

df1 = df[important_cols].copy()

# =========================================================
# 2) Stratified split based on GFAP bins
# =========================================================

df1 = df1.dropna(subset=["GFAP_Q_plasma"]).reset_index(drop=True)

df1["gfap_cat"] = pd.cut(
    df1["GFAP_Q_plasma"],
    bins=[-np.inf, 50, 100, 150, 200, 250, np.inf],
    labels=[1, 2, 3, 4, 5, 6]
)

split = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)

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
            s = s.where(s >= 0, np.nan)
            X[col] = np.log1p(s)
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(self.columns, dtype=object)

# =========================================================
# 5) Feature groups (Full model)
# =========================================================

log_cols = ['NfL_Q_plasma', 'CENTILOIDS_amy', 'META_TEMPORAL_SUVR_tau']

other_num_cols = [
    'pT217_F_plasma', 'AB42_F_plasma', 'AB40_F_plasma',
    'AB42_AB40_F_plasma', 'pT217_AB42_F_plasma',
    'META_TEMPORAL_SUVR_tau_scaled', 'AGE_amy', 'PTEDUCAT_demo'
]

cat_cols = ['PTGENDER_demo', 'PTMARRY_demo', 'APOE_carrier']

# =========================================================
# 6) Pipelines (Full model)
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

try:
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
except TypeError:
    encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)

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
# 7) Preprocessing (fit روی train، transform روی test)
# =========================================================

X_train_prepared = full_pipeline.fit_transform(X_train_raw)
X_test_prepared = full_pipeline.transform(X_test_raw)

print(f"\nX_train_prepared: {X_train_prepared.shape}")
print(f"X_test_prepared : {X_test_prepared.shape}")

feature_names = full_pipeline.get_feature_names_out()

# =========================================================
# 8) Baseline: Full Linear Regression (فقط برای بررسی اولیه)
# =========================================================

lin_reg = LinearRegression()
lin_reg.fit(X_train_prepared, y_train)

# روی full model فقط train R² رو گزارش می‌کنیم (نه تست) چون این baseline اکتشافیه
y_pred_train = lin_reg.predict(X_train_prepared)

print("\n===== FULL MODEL (train-only check) =====")
print(f"Train R² : {r2_score(y_train, y_pred_train):.4f}")

coef_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": lin_reg.coef_
})
coef_df["abs_coef"] = coef_df["coefficient"].abs()
coef_df = coef_df.sort_values("abs_coef", ascending=False).reset_index(drop=True)

print("\n===== FEATURE IMPORTANCE (Full model) =====")
print(coef_df[["feature", "coefficient"]].to_string(index=False))

# =========================================================
# 9) Candidate feature set (Top 4 Features)
# =========================================================

candidate_cols = [
    'NfL_Q_plasma',
    'pT217_F_plasma',
    'AB42_AB40_F_plasma',
    'META_TEMPORAL_SUVR_tau'
]

log_candidate_cols = ['NfL_Q_plasma', 'META_TEMPORAL_SUVR_tau']
nonlog_candidate_cols = ['pT217_F_plasma', 'AB42_AB40_F_plasma']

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

cand_feature_names = candidate_pipeline.get_feature_names_out()

# =========================================================
# 10) Model comparison با Cross-Validation (فقط روی train)
# =========================================================

def cv_report(model, name, X, y, cv=10):
    scores = cross_val_score(
        model, X, y,
        scoring="neg_mean_squared_error",
        cv=cv, n_jobs=-1
    )
    rmse_scores = np.sqrt(-scores)
    print(f"\n===== {name} - Cross Validation (train only) =====")
    print("RMSE per fold:", np.round(rmse_scores, 4))
    print(f"Mean RMSE: {rmse_scores.mean():.4f}")
    print(f"Std RMSE : {rmse_scores.std():.4f}")
    return rmse_scores

# --- Linear Regression ---
lin_reg_cand = LinearRegression()
cv_report(lin_reg_cand, "LINEAR REGRESSION", X_train_cand, y_train)

# --- Decision Tree ---
tree_reg_cand = DecisionTreeRegressor(random_state=42)
cv_report(tree_reg_cand, "DECISION TREE", X_train_cand, y_train)

# --- Random Forest ---
rf_reg_cand = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
cv_report(rf_reg_cand, "RANDOM FOREST", X_train_cand, y_train)

# =========================================================
# 11) Hyperparameter Tuning (فقط روی train، با CV)
# =========================================================

# ---------- GridSearchCV ----------
param_grid = {
    "n_estimators": [100, 150, 200, 300],
    "min_samples_split": [2, 5, 10, 12],
    "min_samples_leaf": [1, 2, 3, 4],
    "max_depth": [None]
}

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    return_train_score=True
)

grid_search.fit(X_train_cand, y_train)

print("\n===== GRID SEARCH RESULTS (train only) =====")
print("Best Params:", grid_search.best_params_)
print("Best CV RMSE:", np.sqrt(-grid_search.best_score_))

# ---------- RandomizedSearchCV ----------
param_distributions = {
    "n_estimators": np.arange(50, 501, 10),
    "min_samples_split": np.arange(2, 21),
    "min_samples_leaf": np.arange(1, 11),
    "max_depth": [None]
}

random_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_distributions=param_distributions,
    n_iter=50,
    cv=5,
    scoring="neg_mean_squared_error",
    random_state=42,
    n_jobs=-1,
    return_train_score=True
)

random_search.fit(X_train_cand, y_train)

print("\n===== RANDOMIZED SEARCH RESULTS (train only) =====")
print("Best Params:", random_search.best_params_)
print("Best CV RMSE:", np.sqrt(-random_search.best_score_))

# =========================================================
# 12) انتخاب بهترین مدل بین Grid و Randomized
# =========================================================

grid_rmse = np.sqrt(-grid_search.best_score_)
random_rmse_cv = np.sqrt(-random_search.best_score_)

if grid_rmse <= random_rmse_cv:
    best_model = grid_search.best_estimator_
    print(f"\n>>> Selected: GridSearch best model (CV RMSE={grid_rmse:.4f})")
else:
    best_model = random_search.best_estimator_
    print(f"\n>>> Selected: RandomizedSearch best model (CV RMSE={random_rmse_cv:.4f})")

# =========================================================
# 13) ارزیابی نهایی روی TEST SET (فقط یک‌بار، در آخر)
# =========================================================

y_pred_test = best_model.predict(X_test_cand)

test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_mae = mean_absolute_error(y_test, y_pred_test)
test_r2 = r2_score(y_test, y_pred_test)

print("\n===== FINAL TEST SET EVALUATION =====")
print(f"Test R²  : {test_r2:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")
print(f"Test MAE : {test_mae:.4f}")

# =========================================================
# 14) Feature Importance نهایی
# =========================================================

importance_df = pd.DataFrame({
    "feature": candidate_cols,
    "importance": best_model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\n===== FINAL MODEL FEATURE IMPORTANCE =====")
print(importance_df.to_string(index=False))

print("\nDone.")
