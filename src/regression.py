
# src/regression.py

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.data_preprocessing import (
    prepare_data,
    create_preprocessor
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT_DIR / "models" / "regression"
REPORT_DIR = ROOT_DIR / "reports" / "regression"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. CREATE SEVEN REGRESSION MODELS
# --------------------------------------------------

def create_models():

    models = {

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        ),

        "SVR": SVR(
            kernel="rbf",
            C=1.0,
            epsilon=0.1
        ),

        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        ),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=None,
            random_state=42
        ),

        "KNN": KNeighborsRegressor(
            n_neighbors=5,
            weights="uniform"
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    }

    return models


# --------------------------------------------------
# 3. CREATE COMPLETE MODEL PIPELINES
# --------------------------------------------------

def create_model_pipelines(
    models,
    numerical_columns,
    categorical_columns
):

    pipelines = {}

    for model_name, estimator in models.items():

        # Each model gets its own preprocessing pipeline
        preprocessor = create_preprocessor(
            numerical_columns,
            categorical_columns
        )

        pipelines[model_name] = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", estimator)
            ]
        )

    return pipelines


# --------------------------------------------------
# 4. CALCULATE REGRESSION METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        actual,
        predicted
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }


# --------------------------------------------------
# 5. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

def train_and_evaluate():

    print("\nLoading prepared student data...")

    data = prepare_data()

    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_reg_train"]
    y_test = data["y_reg_test"]

    print("\nCreating regression models...")

    models = create_models()

    pipelines = create_model_pipelines(
        models,
        data["numerical_columns"],
        data["categorical_columns"]
    )

    results = []
    prediction_records = []

    print("\n========== REGRESSION TRAINING STARTED ==========")

    for model_name, model in pipelines.items():

        print(f"\nTraining: {model_name}")

        # Train using training records only
        model.fit(X_train, y_train)

        # Predict on training and testing data
        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        # Training metrics
        train_metrics = calculate_metrics(
            y_train,
            train_predictions
        )

        # Testing metrics
        test_metrics = calculate_metrics(
            y_test,
            test_predictions
        )

        results.append({
            "Model": model_name,

            "Train MAE": train_metrics["MAE"],
            "Test MAE": test_metrics["MAE"],

            "Train RMSE": train_metrics["RMSE"],
            "Test RMSE": test_metrics["RMSE"],

            "Train R2": train_metrics["R2 Score"],
            "Test R2": test_metrics["R2 Score"]
        })

        # Store actual and predicted marks
        for actual, predicted in zip(
            y_test,
            test_predictions
        ):

            prediction_records.append({
                "Model": model_name,
                "Actual Marks": actual,
                "Predicted Marks": predicted,
                "Predicted Percentage": (
                    np.clip(predicted, 0, 20) / 20
                ) * 100
            })

        # Save complete pipeline
        filename = (
            model_name.lower().replace(" ", "_")
            + ".joblib"
        )

        joblib.dump(
            model,
            MODEL_DIR / filename
        )

        print(
            f"Training MAE: {train_metrics['MAE']:.4f}"
        )

        print(
            f"Testing MAE:  {test_metrics['MAE']:.4f}"
        )

        print(
            f"Testing RMSE: {test_metrics['RMSE']:.4f}"
        )

        print(
            f"Testing R2:   {test_metrics['R2 Score']:.4f}"
        )

    # --------------------------------------------------
    # 6. SAVE MODEL COMPARISON
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    # Lower test MAE is better
    results_df = results_df.sort_values(
        by="Test MAE",
        ascending=True
    )

    results_df.to_csv(
        REPORT_DIR / "regression_results.csv",
        index=False
    )

    # Save individual test predictions
    predictions_df = pd.DataFrame(
        prediction_records
    )

    predictions_df.to_csv(
        REPORT_DIR / "regression_predictions.csv",
        index=False
    )

    print("\n========== REGRESSION MODEL COMPARISON ==========")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nModels saved in:", MODEL_DIR)

    print(
        "\nResults saved in:",
        REPORT_DIR / "regression_results.csv"
    )

    print(
        "\nPredictions saved in:",
        REPORT_DIR / "regression_predictions.csv"
    )

    return results_df


# --------------------------------------------------
# 7. RUN REGRESSION EXPERIMENT
# --------------------------------------------------

if __name__ == "__main__":

    results = train_and_evaluate()

    print("\nAll seven regression models trained!")
