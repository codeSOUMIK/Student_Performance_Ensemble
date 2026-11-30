
# src/classification.py

from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.data_preprocessing import (
    prepare_data,
    create_preprocessor
)


# --------------------------------------------------
# 1. PROJECT PATHS AND CLASS LABELS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT_DIR / "models" / "classification"
REPORT_DIR = ROOT_DIR / "reports" / "classification"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_TO_INT = {
    "Poor": 0,
    "Average": 1,
    "Good": 2,
    "Excellent": 3
}

INT_TO_CLASS = {
    value: key for key, value in CLASS_TO_INT.items()
}

CLASS_LABELS = [0, 1, 2, 3]

CLASS_NAMES = [
    "Poor",
    "Average",
    "Good",
    "Excellent"
]


# --------------------------------------------------
# 2. CREATE THE SEVEN CLASSIFICATION MODELS
# --------------------------------------------------

def create_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            random_state=42
        ),

        "XGBoost": XGBClassifier(
            objective="multi:softprob",
            num_class=4,
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=None,
            random_state=42
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="uniform"
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    }

    return models


# --------------------------------------------------
# 3. BUILD COMPLETE MODEL PIPELINES
# --------------------------------------------------

def create_model_pipelines(
    models,
    numerical_columns,
    categorical_columns
):

    pipelines = {}

    for model_name, estimator in models.items():

        # Every model gets its own preprocessing pipeline.
        # This prevents preprocessing leakage.
        preprocessor = create_preprocessor(
            numerical_columns,
            categorical_columns
        )

        pipelines[model_name] = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator)
            ]
        )

    return pipelines


# --------------------------------------------------
# 4. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

def train_and_evaluate():

    print("\nLoading prepared student data...")

    data = prepare_data()

    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_cls_train"].map(CLASS_TO_INT)
    y_test = data["y_cls_test"].map(CLASS_TO_INT)

    if y_train.isna().any() or y_test.isna().any():
        raise ValueError("Unknown performance category found.")

    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    # Check that all four classes are represented in training.
    if set(y_train.unique()) != set(CLASS_LABELS):
        raise ValueError(
            "Not all four performance categories appear in "
            "the training data. Check the category distribution."
        )

    print("\nCreating classification models...")

    models = create_models()

    pipelines = create_model_pipelines(
        models,
        data["numerical_columns"],
        data["categorical_columns"]
    )

    results = []

    print("\n========== MODEL TRAINING STARTED ==========")

    for model_name, model in pipelines.items():

        print(f"\nTraining: {model_name}")

        # Train only on training data
        model.fit(X_train, y_train)

        # Predictions
        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        # Calculate metrics
        train_accuracy = accuracy_score(
            y_train,
            train_predictions
        )

        test_accuracy = accuracy_score(
            y_test,
            test_predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            test_predictions
        )

        precision = precision_score(
            y_test,
            test_predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            test_predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            test_predictions,
            average="macro",
            zero_division=0
        )

        # Store results
        results.append({
            "Model": model_name,
            "Train Accuracy": train_accuracy,
            "Test Accuracy": test_accuracy,
            "Balanced Accuracy": balanced_accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        # Save trained pipeline
        model_filename = (
            model_name.lower().replace(" ", "_") + ".joblib"
        )

        joblib.dump(
            model,
            MODEL_DIR / model_filename
        )

        # Print results
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Testing Accuracy:  {test_accuracy:.4f}")
        print(f"Precision:         {precision:.4f}")
        print(f"Recall:            {recall:.4f}")
        print(f"F1 Score:          {f1:.4f}")

        # Detailed classification report
        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                test_predictions,
                labels=CLASS_LABELS,
                target_names=CLASS_NAMES,
                zero_division=0
            )
        )

        # Confusion matrix
        cm = confusion_matrix(
            y_test,
            test_predictions,
            labels=CLASS_LABELS
        )

        cm_df = pd.DataFrame(
            cm,
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        )

        cm_filename = (
            model_name.lower().replace(" ", "_")
            + "_confusion_matrix.csv"
        )

        cm_df.to_csv(REPORT_DIR / cm_filename)

    # --------------------------------------------------
    # 5. SAVE COMPARISON RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    results_path = REPORT_DIR / "classification_results.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    # Save category mapping for future application use
    mapping_path = MODEL_DIR / "class_mapping.json"

    with open(mapping_path, "w") as file:
        json.dump(INT_TO_CLASS, file, indent=4)

    print("\n========== MODEL COMPARISON ==========")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nModels saved in:", MODEL_DIR)
    print("Results saved in:", results_path)

    return results_df


# --------------------------------------------------
# 6. RUN THE CLASSIFICATION EXPERIMENT
# --------------------------------------------------

if __name__ == "__main__":

    results = train_and_evaluate()

    print("\nAll seven classification models trained!")
