
# src/model_comparison.py

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

CLASSIFICATION_DIR = BASE_DIR / "reports" / "classification"
REGRESSION_DIR = BASE_DIR / "reports" / "regression"
ENSEMBLE_DIR = BASE_DIR / "reports" / "ensemble"
TUNING_DIR = BASE_DIR / "reports" / "tuning"

OUTPUT_DIR = BASE_DIR / "reports" / "final_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. HELPER FUNCTION
# ==========================================

def read_report(path, model_type):
    if not path.exists():
        print(f"Skipping missing report: {path}")
        return None

    df = pd.read_csv(path)

    if "Model" not in df.columns:
        print(f"Invalid report: {path}")
        return None

    df["Source"] = model_type
    return df


def combine_reports(paths, model_type):
    frames = []

    for path in paths:
        df = read_report(path, model_type)

        if df is not None:
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True, sort=False)


# ==========================================
# 3. CLASSIFICATION COMPARISON
# ==========================================

def compare_classification():

    paths = [
        CLASSIFICATION_DIR / "classification_results.csv",
        ENSEMBLE_DIR / "classification_ensemble_results.csv",
        TUNING_DIR / "classification_tuning_results.csv"
    ]

    results = combine_reports(paths, "Classification")

    if results.empty:
        print("No classification reports found.")
        return results

    results = results.drop_duplicates(
        subset=["Model", "Source"],
        keep="last"
    )

    results = results.sort_values(
        by="F1 Score" if "F1 Score" in results.columns
        else "Test F1",
        ascending=False,
        na_position="last"
    )

    results.to_csv(
        OUTPUT_DIR / "all_classification_comparison.csv",
        index=False
    )

    print("\nCLASSIFICATION COMPARISON")
    print(results.to_string(index=False))

    # Plot available test accuracy values
    accuracy_column = (
        "Test Accuracy"
        if "Test Accuracy" in results.columns
        else None
    )

    if accuracy_column:
        plot_df = results.dropna(subset=[accuracy_column])

        plt.figure(figsize=(12, 6))
        plt.bar(
            plot_df["Model"],
            plot_df[accuracy_column] * 100
        )

        plt.title("Classification Model Test Accuracy")
        plt.xlabel("Models")
        plt.ylabel("Accuracy (%)")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "classification_accuracy.png",
            dpi=300
        )
        plt.close()

    return results


# ==========================================
# 4. REGRESSION COMPARISON
# ==========================================

def compare_regression():

    paths = [
        REGRESSION_DIR / "regression_results.csv",
        ENSEMBLE_DIR / "regression_ensemble_results.csv",
        TUNING_DIR / "regression_tuning_results.csv"
    ]

    results = combine_reports(paths, "Regression")

    if results.empty:
        print("No regression reports found.")
        return results

    results = results.drop_duplicates(
        subset=["Model", "Source"],
        keep="last"
    )

    results = results.sort_values(
        by="Test MAE",
        ascending=True,
        na_position="last"
    )

    results.to_csv(
        OUTPUT_DIR / "all_regression_comparison.csv",
        index=False
    )

    print("\nREGRESSION COMPARISON")
    print(results.to_string(index=False))

    plot_df = results.dropna(subset=["Test MAE"])

    plt.figure(figsize=(12, 6))
    plt.bar(
        plot_df["Model"],
        plot_df["Test MAE"]
    )

    plt.title("Regression Model Test MAE")
    plt.xlabel("Models")
    plt.ylabel("Mean Absolute Error")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "regression_mae.png",
        dpi=300
    )
    plt.close()

    return results


# ==========================================
# 5. FINAL MODEL RECOMMENDATION
# ==========================================

def recommend_models(classification, regression):

    print("\n========== FINAL MODEL RECOMMENDATIONS ==========")

    if not classification.empty:

        # Handle both original and tuned result column names.
        score_column = (
            "F1 Score"
            if "F1 Score" in classification.columns
            else "Test F1"
        )

        available = classification.dropna(
            subset=[score_column]
        )

        if not available.empty:
            best = available.loc[
                available[score_column].idxmax()
            ]

            print("\nBest classification model:")
            print("Model:", best["Model"])
            print("Source:", best["Source"])
            print("Macro F1:", best[score_column])

    if not regression.empty:

        available = regression.dropna(subset=["Test MAE"])

        if not available.empty:
            best = available.loc[
                available["Test MAE"].idxmin()
            ]

            print("\nBest regression model:")
            print("Model:", best["Model"])
            print("Source:", best["Source"])
            print("Test MAE:", best["Test MAE"])


# ==========================================
# 6. MAIN
# ==========================================

def main():

    classification = compare_classification()
    regression = compare_regression()

    recommend_models(
        classification,
        regression
    )

    print("\nComparison completed!")
    print("Reports saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
