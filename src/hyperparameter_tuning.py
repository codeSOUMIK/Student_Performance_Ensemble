# src/hyperparameter_tuning.py

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    KFold
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier, XGBRegressor

from src.data_preprocessing import (
    prepare_data,
    create_preprocessor
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models" / "tuned"
REPORT_DIR = BASE_DIR / "reports" / "tuning"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CLASS LABEL MAPPING
# ==========================================

CLASS_TO_INT = {
    "Poor": 0,
    "Average": 1,
    "Good": 2,
    "Excellent": 3
}


# ==========================================
# 3. HELPER FUNCTION
# ==========================================

def create_pipeline(model, data):

    preprocessor = create_preprocessor(
        data["numerical_columns"],
        data["categorical_columns"]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# ==========================================
# 4. CLASSIFICATION TUNING
# ==========================================

def tune_classification():

    print("\n========== CLASSIFICATION TUNING ==========")

    data = prepare_data()

    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = (
        data["y_cls_train"]
        .astype(str)
        .map(CLASS_TO_INT)
    )

    y_test = (
        data["y_cls_test"]
        .astype(str)
        .map(CLASS_TO_INT)
    )

    if y_train.isna().any() or y_test.isna().any():
        raise ValueError("Unknown classification label found.")

    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    model_configs = {

        "gradient_boosting": {
            "model": GradientBoostingClassifier(
                random_state=42
            ),
            "params": {
                "model__n_estimators": [50, 100, 150, 200],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__min_samples_split": [2, 4, 6],
                "model__min_samples_leaf": [1, 2, 4]
            }
        },

        "xgboost": {
            "model": XGBClassifier(
                objective="multi:softprob",
                num_class=4,
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=1
            ),
            "params": {
                "model__n_estimators": [50, 100, 150, 200],
                "model__max_depth": [2, 3, 4, 5],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__subsample": [0.7, 0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
                "model__reg_lambda": [1, 2, 5, 10]
            }
        },

        "logistic_regression": {
            "model": LogisticRegression(
                max_iter=3000,
                random_state=42
            ),
            "params": [
                {
                    "model__C": [0.01, 0.1, 1, 10, 100],
                    "model__solver": ["lbfgs"],
                    "model__class_weight": [None, "balanced"]
                }
            ]
        }
    }

    results = []

    for name, config in model_configs.items():

        print(f"\nTuning {name}...")

        pipeline = create_pipeline(
            config["model"],
            data
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=config["params"],
            n_iter=12,
            scoring="f1_macro",
            cv=cv,
            random_state=42,
            n_jobs=1,
            refit=True,
            verbose=1,
            error_score="raise"
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        predictions = best_model.predict(X_test)

        metrics = {
            "Model": name,
            "Best CV Macro F1": search.best_score_,
            "Test Accuracy": accuracy_score(
                y_test, predictions
            ),
            "Balanced Accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "Precision": precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ),
            "Recall": recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ),
            "Test F1": f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ),
            "Best Parameters": str(search.best_params_)
        }

        results.append(metrics)

        joblib.dump(
            best_model,
            MODEL_DIR / f"classification_{name}_tuned.joblib"
        )

        print("Best parameters:", search.best_params_)
        print("Best CV Macro F1:", round(search.best_score_, 4))
        print("Test F1:", round(metrics["Test F1"], 4))

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "classification_tuning_results.csv",
        index=False
    )

    return results_df


# ==========================================
# 5. REGRESSION TUNING
# ==========================================

def tune_regression():

    print("\n========== REGRESSION TUNING ==========")

    data = prepare_data()

    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_reg_train"]
    y_test = data["y_reg_test"]

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    model_configs = {

        "random_forest": {
            "model": RandomForestRegressor(
                random_state=42,
                n_jobs=1
            ),
            "params": {
                "model__n_estimators": [100, 200, 300, 400],
                "model__max_depth": [None, 5, 8, 12],
                "model__min_samples_split": [2, 4, 6, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [1.0, "sqrt", 0.8]
            }
        },

        "xgboost": {
            "model": XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_jobs=1
            ),
            "params": {
                "model__n_estimators": [50, 100, 150, 200],
                "model__max_depth": [2, 3, 4, 5],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__subsample": [0.7, 0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
                "model__reg_lambda": [1, 2, 5, 10]
            }
        },

        "gradient_boosting": {
            "model": GradientBoostingRegressor(
                random_state=42
            ),
            "params": {
                "model__n_estimators": [50, 100, 150, 200],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__min_samples_split": [2, 4, 6],
                "model__min_samples_leaf": [1, 2, 4],
                "model__loss": ["squared_error", "huber"]
            }
        }
    }

    results = []

    for name, config in model_configs.items():

        print(f"\nTuning {name}...")

        pipeline = create_pipeline(
            config["model"],
            data
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=config["params"],
            n_iter=12,
            scoring="neg_mean_absolute_error",
            cv=cv,
            random_state=42,
            n_jobs=1,
            refit=True,
            verbose=1,
            error_score="raise"
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        predictions = best_model.predict(X_test)

        metrics = {
            "Model": name,
            "Best CV MAE": -search.best_score_,
            "Test MAE": mean_absolute_error(
                y_test, predictions
            ),
            "Test RMSE": np.sqrt(
                mean_squared_error(y_test, predictions)
            ),
            "Test R2": r2_score(
                y_test, predictions
            ),
            "Best Parameters": str(search.best_params_)
        }

        results.append(metrics)

        joblib.dump(
            best_model,
            MODEL_DIR / f"regression_{name}_tuned.joblib"
        )

        print("Best parameters:", search.best_params_)
        print("Best CV MAE:", round(-search.best_score_, 4))
        print("Test MAE:", round(metrics["Test MAE"], 4))
        print("Test R2:", round(metrics["Test R2"], 4))

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "regression_tuning_results.csv",
        index=False
    )

    return results_df


# ==========================================
# 6. MAIN FUNCTION
# ==========================================

def main():

    classification_results = tune_classification()

    regression_results = tune_regression()

    print("\n========== CLASSIFICATION RESULTS ==========")
    print(classification_results.to_string(index=False))

    print("\n========== REGRESSION RESULTS ==========")
    print(regression_results.to_string(index=False))

    print("\nHyperparameter tuning completed!")


if __name__ == "__main__":
    main()