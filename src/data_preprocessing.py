
# src/data_preprocessing.py

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "student-mat.csv"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD AND CLEAN DATA
# --------------------------------------------------

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    # UCI student dataset uses semicolon separator
    df = pd.read_csv(DATA_PATH, sep=";")

    print("Original dataset shape:", df.shape)

    # Remove exact duplicate records
    df = df.drop_duplicates().copy()

    # Replace infinite values with missing values
    df = df.replace([np.inf, -np.inf], np.nan)

    # Final grade is required to create our targets
    df = df.dropna(subset=["G3"]).copy()

    print("Cleaned dataset shape:", df.shape)

    return df


# --------------------------------------------------
# 3. CREATE TARGET VARIABLES
# --------------------------------------------------

def create_targets(df):

    # Regression target: final marks
    y_regression = df["G3"].astype(float).copy()

    # Classification target: performance category
    y_classification = pd.cut(
        y_regression,
        bins=[-1, 9, 11, 15, 20],
        labels=[
            "Poor",
            "Average",
            "Good",
            "Excellent"
        ]
    )

    if y_classification.isna().any():
        raise ValueError(
            "Some G3 values could not be assigned "
            "to a performance category."
        )

    return y_regression, y_classification


# --------------------------------------------------
# 4. SEPARATE INPUT FEATURES
# --------------------------------------------------

def separate_features(df):

    y_regression, y_classification = create_targets(df)

    # Remove G3 from input features
    # Otherwise, the model would already know the answer.
    X = df.drop(columns=["G3"]).copy()

    return X, y_regression, y_classification


# --------------------------------------------------
# 5. IDENTIFY COLUMN TYPES
# --------------------------------------------------

def identify_columns(X):

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    return numerical_columns, categorical_columns


# --------------------------------------------------
# 6. CREATE PREPROCESSING PIPELINE
# --------------------------------------------------

def create_preprocessor(
    numerical_columns,
    categorical_columns
):

    # Numerical data processing
    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Categorical data processing
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # Combine both pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ],
        remainder="drop"
    )

    return preprocessor


# --------------------------------------------------
# 7. PREPARE TRAINING AND TESTING DATA
# --------------------------------------------------

def prepare_data():

    # Load dataset
    df = load_dataset()

    # Separate features and targets
    X, y_regression, y_classification = separate_features(df)

    # Identify column types
    numerical_columns, categorical_columns = identify_columns(X)

    print("\nNumerical columns:", len(numerical_columns))
    print("Categorical columns:", len(categorical_columns))

    # Check category distribution before splitting
    print("\nPerformance category distribution:")
    print(y_classification.value_counts().sort_index())

    class_counts = y_classification.value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "At least one performance category has fewer "
            "than 2 records. Stratified splitting is not possible."
        )

    # Split all features and both targets together
    (
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_cls_train,
        y_cls_test
    ) = train_test_split(
        X,
        y_regression,
        y_classification,
        test_size=0.20,
        random_state=42,
        stratify=y_classification
    )

    # Create an UNFITTED preprocessor.
    # It will be fitted inside each model pipeline.
    preprocessor = create_preprocessor(
        numerical_columns,
        categorical_columns
    )

    # Save a copy for inspection and reporting.
    analyzed_df = X.copy()
    analyzed_df["G3"] = y_regression
    analyzed_df["performance"] = y_classification

    analyzed_df.to_csv(
        PROCESSED_DIR / "student_analyzed.csv",
        index=False
    )

    print("\n---------- DATA SPLIT SUMMARY ----------")

    print("Total records:", len(X))
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nTraining feature shape:", X_train.shape)
    print("Testing feature shape:", X_test.shape)

    print("\nRegression target shape:")
    print("Train:", y_reg_train.shape)
    print("Test:", y_reg_test.shape)

    print("\nClassification target shape:")
    print("Train:", y_cls_train.shape)
    print("Test:", y_cls_test.shape)

    print("\nTraining category distribution:")
    print(y_cls_train.value_counts().sort_index())

    print("\nTesting category distribution:")
    print(y_cls_test.value_counts().sort_index())

    return {
        "X_train": X_train,
        "X_test": X_test,

        "y_reg_train": y_reg_train,
        "y_reg_test": y_reg_test,

        "y_cls_train": y_cls_train,
        "y_cls_test": y_cls_test,

        "preprocessor": preprocessor,

        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns
    }


# --------------------------------------------------
# 8. RUN THIS FILE DIRECTLY
# --------------------------------------------------

if __name__ == "__main__":

    data = prepare_data()

    print("\nPreprocessing preparation completed!")
