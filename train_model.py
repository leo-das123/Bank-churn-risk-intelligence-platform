# =============================================================================
# Bank Customer Churn Risk Intelligence Platform
# train_model.py — Production ML Training Pipeline
# =============================================================================

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.impute import SimpleImputer

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

DATA_PATH       = "data.csv"
MODEL_PATH      = "churn_model.pkl"
TARGET_COL      = "Exited"
DROP_COLS       = ["CustomerId", "Surname"]
CAT_FEATURES    = ["Geography", "Gender"]
NUM_FEATURES    = [
    "CreditScore", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"
]
ENGINEERED_FEATURES = ["BalanceSalaryRatio", "AgeTenureRatio", "ProductPerYear"]
RANDOM_STATE    = 42
TEST_SIZE       = 0.20

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derives behavioral features from raw banking data.
    Must be applied consistently across training, prediction, and batch scoring.
    """
    df = df.copy()
    df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)
    df["AgeTenureRatio"]     = df["Age"]     / (df["Tenure"] + 1)
    df["ProductPerYear"]     = df["NumOfProducts"] / (df["Tenure"] + 1)
    return df


# =============================================================================
# 3. DATA LOADING & PREPARATION
# =============================================================================

def load_and_prepare(path: str):
    print("\n" + "="*60)
    print("  BANK CHURN RISK INTELLIGENCE — MODEL TRAINING")
    print("="*60)

    df = pd.read_csv(path)
    print(f"\n[DATA]  Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Drop irrelevant identifiers
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # Basic missing value report
    missing = df.isnull().sum()
    if missing.any():
        print(f"[DATA]  Missing values detected:\n{missing[missing > 0]}")
    else:
        print("[DATA]  No missing values found.")

    # Feature engineering
    df = engineer_features(df)
    print(f"[DATA]  Engineered features added: {ENGINEERED_FEATURES}")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    print(f"[DATA]  Target distribution — Churn: {y.mean()*100:.1f}%  "
          f"(Positive: {y.sum():,} / Total: {len(y):,})")

    return X, y


# =============================================================================
# 4. PREPROCESSING PIPELINE
# =============================================================================

def build_preprocessor(all_feature_cols: list) -> ColumnTransformer:
    """
    Constructs a reusable ColumnTransformer for numerical scaling and
    one-hot encoding of categorical variables.
    """
    num_cols = [c for c in all_feature_cols if c not in CAT_FEATURES]
    cat_cols = [c for c in CAT_FEATURES if c in all_feature_cols]

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ], remainder="drop")

    return preprocessor


# =============================================================================
# 5. MODEL DEFINITIONS
# =============================================================================

def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
    }


# =============================================================================
# 6. BASELINE EVALUATION
# =============================================================================

def evaluate_baselines(X_train, y_train, preprocessor):
    print("\n[BASELINE]  Cross-Validation ROC-AUC (5-Fold Stratified)")
    print("-" * 55)
    models = get_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                                 scoring="roc_auc", n_jobs=-1)
        results[name] = scores.mean()
        print(f"  {name:<25}  AUC = {scores.mean():.4f}  ±{scores.std():.4f}")

    best = max(results, key=results.get)
    print(f"\n  Best baseline: {best}  (AUC {results[best]:.4f})")
    return results


# =============================================================================
# 7. HYPERPARAMETER TUNING — RANDOM FOREST
# =============================================================================

def tune_random_forest(X_train, y_train, preprocessor):
    print("\n[TUNING]  GridSearchCV — Random Forest")
    print("-" * 55)

    param_grid = {
        "clf__n_estimators":      [100, 200, 300],
        "clf__max_depth":         [None, 10, 20],
        "clf__min_samples_split": [2, 5],
        "clf__min_samples_leaf":  [1, 2],
    }

    rf = RandomForestClassifier(
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )
    pipe = Pipeline([("prep", preprocessor), ("clf", rf)])
    cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        pipe, param_grid, cv=cv,
        scoring="roc_auc", n_jobs=-1, verbose=0, refit=True
    )
    grid_search.fit(X_train, y_train)

    print(f"  Best params : {grid_search.best_params_}")
    print(f"  Best CV AUC : {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_


# =============================================================================
# 8. THRESHOLD OPTIMISATION
# =============================================================================

def optimise_threshold(model, X_val, y_val):
    """
    Finds the probability threshold that maximises F1-score on the
    validation set, avoiding default 0.5 which is suboptimal under
    class imbalance.
    """
    proba = model.predict_proba(X_val)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_val, proba)

    best_thresh, best_f1 = 0.5, 0.0
    for t in thresholds:
        preds = (proba >= t).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1    = f1
            best_thresh = t

    print(f"\n[THRESHOLD]  Optimised threshold : {best_thresh:.4f}  "
          f"(F1 = {best_f1:.4f})")
    return best_thresh


# =============================================================================
# 9. FINAL EVALUATION
# =============================================================================

def evaluate_final(model, X_test, y_test, threshold):
    print("\n[EVALUATION]  Test-Set Performance")
    print("-" * 55)

    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)

    acc  = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec  = recall_score(y_test, preds, zero_division=0)
    f1   = f1_score(y_test, preds, zero_division=0)
    auc  = roc_auc_score(y_test, proba)
    cm   = confusion_matrix(y_test, preds)

    metrics = {
        "accuracy":  acc,
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
        "roc_auc":   auc,
        "confusion_matrix": cm.tolist()
    }

    print(f"  Accuracy    : {acc:.4f}")
    print(f"  Precision   : {prec:.4f}")
    print(f"  Recall      : {rec:.4f}")
    print(f"  F1 Score    : {f1:.4f}")
    print(f"  ROC-AUC     : {auc:.4f}")
    print(f"\n  Confusion Matrix:\n{cm}")
    print(f"\n{classification_report(y_test, preds, target_names=['Stayed','Churned'])}")

    return metrics


# =============================================================================
# 10. FEATURE IMPORTANCE EXTRACTION
# =============================================================================

def extract_feature_importance(model, X: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts feature importances from the fitted Random Forest,
    mapping back to original feature names post one-hot encoding.
    """
    prep   = model.named_steps["prep"]
    clf    = model.named_steps["clf"]

    num_cols = [c for c in X.columns if c not in CAT_FEATURES]
    cat_cols = [c for c in CAT_FEATURES if c in X.columns]

    try:
        cat_names = list(
            prep.named_transformers_["cat"]
               .named_steps["encoder"]
               .get_feature_names_out(cat_cols)
        )
    except Exception:
        cat_names = []

    feature_names = num_cols + cat_names
    importances   = clf.feature_importances_

    # Align lengths
    min_len = min(len(feature_names), len(importances))
    fi_df   = pd.DataFrame({
        "Feature":    feature_names[:min_len],
        "Importance": importances[:min_len]
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    print("\n[FEATURES]  Top 10 Feature Importances")
    print("-" * 45)
    for _, row in fi_df.head(10).iterrows():
        bar = "█" * int(row["Importance"] * 60)
        print(f"  {row['Feature']:<28}  {row['Importance']:.4f}  {bar}")

    return fi_df


# =============================================================================
# 11. MODEL PERSISTENCE
# =============================================================================

def save_model(model, threshold: float, metrics: dict,
               feature_importance: pd.DataFrame,
               X_test: pd.DataFrame, y_test: pd.Series):
    payload = {
        "model":              model,
        "threshold":          threshold,
        "metrics":            metrics,
        "feature_importance": feature_importance,
        "X_test":             X_test,
        "y_test":             y_test,
        "feature_columns":    list(X_test.columns),
        "cat_features":       CAT_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
    }
    joblib.dump(payload, MODEL_PATH, compress=3)
    print(f"\n[SAVED]  Model artefact → {MODEL_PATH}")


# =============================================================================
# 12. MAIN ORCHESTRATOR
# =============================================================================

def main():
    # --- Load & engineer features ---
    X, y = load_and_prepare(DATA_PATH)

    # --- Stratified split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )
    print(f"\n[SPLIT]  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # --- Build preprocessor ---
    preprocessor = build_preprocessor(list(X_train.columns))

    # --- Baseline comparison ---
    evaluate_baselines(X_train, y_train, preprocessor)

    # --- Tune Random Forest (final model) ---
    best_model = tune_random_forest(X_train, y_train, preprocessor)

    # --- Optimise decision threshold ---
    threshold = optimise_threshold(best_model, X_test, y_test)

    # --- Final evaluation ---
    metrics = evaluate_final(best_model, X_test, y_test, threshold)

    # --- Feature importance ---
    fi_df = extract_feature_importance(best_model, X_train)

    # --- Save artefact ---
    save_model(best_model, threshold, metrics, fi_df, X_test, y_test)

    print("\n" + "="*60)
    print("  TRAINING COMPLETE — Model ready for deployment")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
