# src/ensemble.py

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor,
    VotingClassifier,
    StackingClassifier,
    VotingRegressor,
    StackingRegressor
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import StratifiedKFold, KFold
from xgboost import XGBClassifier, XGBRegressor

from src.data_preprocessing import prepare_data, create_preprocessor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models" / "ensemble"
REPORT_DIR = BASE_DIR / "reports" / "ensemble"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. CLASS LABEL MAPPING
# --------------------------------------------------

CLASS_TO_INT = {
    "Poor": 0,
    "Average": 1,
    "Good": 2,
    "Excellent": 3
}

INT_TO_CLASS = {
    value: key for key, value in CLASS_TO_INT.items()
}


# --------------------------------------------------
# 3. CREATE CLASSIFICATION PIPELINES
# --------------------------------------------------

def create_classification_pipelines(
    numerical_columns,
    categorical_columns
):

    models = {
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ),

        "xgboost": XGBClassifier(
            objective="multi:softprob",
            num_class=4,
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=1
        ),

        "logistic_regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        )
    }

    pipelines = {}

    for name, model in models.items():

        preprocessor = create_preprocessor(
            numerical_columns,
            categorical_columns
        )

        pipelines[name] = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    return pipelines


# --------------------------------------------------
# 4. CREATE REGRESSION PIPELINES
# --------------------------------------------------

def create_regression_pipelines(
    numerical_columns,
    categorical_columns
):

    models = {
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=1
        ),

        "xgboost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=1
        ),

        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    }

    pipelines = {}

    for name, model in models.items():

        preprocessor = create_preprocessor(
            numerical_columns,
            categorical_columns
        )

        pipelines[name] = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    return pipelines


# --------------------------------------------------
# 5. CLASSIFICATION ENSEMBLES
# --------------------------------------------------

def train_classification_ensembles():

    print("\n========== CLASSIFICATION ENSEMBLES ==========")

    data = prepare_data()

    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_cls_train"].astype(str).map(CLASS_TO_INT)
    y_test = data["y_cls_test"].astype(str).map(CLASS_TO_INT)

    if y_train.isna().any() or y_test.isna().any():
        raise ValueError("Unknown classification label found.")

    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    base_models = create_classification_pipelines(
        data["numerical_columns"],
        data["categorical_columns"]
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    ensembles = {

        "hard_voting": VotingClassifier(
            estimators=list(base_models.items()),
            voting="hard",
            n_jobs=1
        ),

        "soft_voting": VotingClassifier(
            estimators=list(base_models.items()),
            voting="soft",
            n_jobs=1
        ),

        "stacking": StackingClassifier(
            estimators=list(base_models.items()),
            final_estimator=LogisticRegression(
                max_iter=2000,
                random_state=42
            ),
            stack_method="predict_proba",
            cv=cv,
            n_jobs=1
        )
    }

    results = []

    for name, ensemble in ensembles.items():

        print(f"\nTraining {name}...")

        ensemble.fit(X_train, y_train)

        train_predictions = ensemble.predict(X_train)
        test_predictions = ensemble.predict(X_test)

        metrics = {
            "Model": name,
            "Train Accuracy": accuracy_score(
                y_train, train_predictions
            ),
            "Test Accuracy": accuracy_score(
                y_test, test_predictions
            ),
            "Balanced Accuracy": balanced_accuracy_score(
                y_test, test_predictions
            ),
            "Precision": precision_score(
                y_test, test_predictions,
                average="macro",
                zero_division=0
            ),
            "Recall": recall_score(
                y_test, test_predictions,
                average="macro",
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, test_predictions,
                average="macro",
                zero_division=0
            )
        }

        results.append(metrics)

        # Save trained model
        joblib.dump(
            ensemble,
            MODEL_DIR / f"classification_{name}.joblib"
        )

        # Save confusion matrix
        matrix = confusion_matrix(
            y_test,
            test_predictions,
            labels=[0, 1, 2, 3]
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=["Poor", "Average", "Good", "Excellent"],
            columns=["Poor", "Average", "Good", "Excellent"]
        )

        matrix_df.to_csv(
            REPORT_DIR / f"classification_{name}_confusion_matrix.csv"
        )

        print(classification_report(
            y_test,
            test_predictions,
            labels=[0, 1, 2, 3],
            target_names=["Poor", "Average", "Good", "Excellent"],
            zero_division=0
        ))

        print(f"Test Accuracy: {metrics['Test Accuracy']:.4f}")
        print(f"F1 Score: {metrics['F1 Score']:.4f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "classification_ensemble_results.csv",
        index=False
    )

    return results_df


# --------------------------------------------------
# 6. REGRESSION ENSEMBLES
# --------------------------------------------------

def train_regression_ensembles():

    print("\n========== REGRESSION ENSEMBLES ==========")

    data = prepare_data()

    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_reg_train"]
    y_test = data["y_reg_test"]

    base_models = create_regression_pipelines(
        data["numerical_columns"],
        data["categorical_columns"]
    )

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    ensembles = {

        "voting": VotingRegressor(
            estimators=list(base_models.items()),
            n_jobs=1
        ),

        "stacking": StackingRegressor(
            estimators=list(base_models.items()),
            final_estimator=Ridge(alpha=1.0),
            cv=cv,
            n_jobs=1
        )
    }

    results = []

    for name, ensemble in ensembles.items():

        print(f"\nTraining {name} regressor...")

        ensemble.fit(X_train, y_train)

        train_predictions = ensemble.predict(X_train)
        test_predictions = ensemble.predict(X_test)

        metrics = {
            "Model": name,
            "Train MAE": mean_absolute_error(
                y_train, train_predictions
            ),
            "Test MAE": mean_absolute_error(
                y_test, test_predictions
            ),
            "Train RMSE": np.sqrt(
                mean_squared_error(y_train, train_predictions)
            ),
            "Test RMSE": np.sqrt(
                mean_squared_error(y_test, test_predictions)
            ),
            "Train R2": r2_score(
                y_train, train_predictions
            ),
            "Test R2": r2_score(
                y_test, test_predictions
            )
        }

        results.append(metrics)

        # Save trained model
        joblib.dump(
            ensemble,
            MODEL_DIR / f"regression_{name}.joblib"
        )

        # Save predictions
        predictions_df = pd.DataFrame({
            "Actual Marks": y_test.to_numpy(),
            "Predicted Marks Raw": test_predictions,
            "Predicted Marks Bounded": np.clip(
                test_predictions, 0, 20
            ),
            "Predicted Percentage": (
                np.clip(test_predictions, 0, 20) / 20
            ) * 100
        })

        predictions_df.to_csv(
            REPORT_DIR / f"regression_{name}_predictions.csv",
            index=False
        )

        print(f"Test MAE: {metrics['Test MAE']:.4f}")
        print(f"Test RMSE: {metrics['Test RMSE']:.4f}")
        print(f"Test R2: {metrics['Test R2']:.4f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "regression_ensemble_results.csv",
        index=False
    )

    return results_df


# --------------------------------------------------
# 7. MAIN FUNCTION
# --------------------------------------------------

def main():

    classification_results = train_classification_ensembles()

    regression_results = train_regression_ensembles()

    print("\n========== CLASSIFICATION SUMMARY ==========")
    print(classification_results.to_string(index=False))

    print("\n========== REGRESSION SUMMARY ==========")
    print(regression_results.to_string(index=False))

    print("\nAll ensemble models trained successfully!")


if __name__ == "__main__":
    main()