
# app.py

from pathlib import Path
from datetime import datetime
import io

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px


from src.database import (
    initialize_database,
    save_student,
    save_prediction,
    get_all_predictions,
    search_predictions,
    get_dashboard_statistics
)

from src.pdf_reports import generate_prediction_pdf


# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "raw" / "student-mat.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    .main-title {
        font-size: 32px;
        font-weight: 700;
        color: #2563eb;
    }

    .subtitle {
        font-size: 16px;
        color: #64748b;
    }

    .metric-card {
        padding: 18px;
        border-radius: 12px;
        background-color: #f1f5f9;
        text-align: center;
    }

    .small-note {
        color: #64748b;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD DATASET
# ==========================================

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH, sep=";")

    if "G3" not in df.columns:
        raise ValueError("G3 target column is missing.")

    return df


# ==========================================
# 5. FIND AVAILABLE MODELS
# ==========================================

def find_model(candidates):

    for path in candidates:

        if path.exists():
            return path

    return None


CLASSIFICATION_CANDIDATES = [
    MODEL_DIR / "tuned" /
    "classification_gradient_boosting_tuned.joblib",

    MODEL_DIR / "ensemble" /
    "classification_stacking.joblib",

    MODEL_DIR / "ensemble" /
    "classification_soft_voting.joblib",

    MODEL_DIR / "ensemble" /
    "classification_hard_voting.joblib"
]


REGRESSION_CANDIDATES = [
    MODEL_DIR / "tuned" /
    "regression_random_forest_tuned.joblib",

    MODEL_DIR / "tuned" /
    "regression_xgboost_tuned.joblib",

    MODEL_DIR / "ensemble" /
    "regression_stacking.joblib",

    MODEL_DIR / "ensemble" /
    "regression_voting.joblib"
]


@st.cache_resource
def load_model(model_path):

    return joblib.load(model_path)


# ==========================================
# 6. CLASSIFICATION LABELS
# ==========================================

CLASS_LABELS = {
    0: "Poor",
    1: "Average",
    2: "Good",
    3: "Excellent"
}


# ==========================================
# 7. STUDENT INPUT FORM
# ==========================================

def student_input_form(df):

    st.subheader("Enter Student Information")

    st.write(
        "Fill in the student's details to predict "
        "their academic performance."
    )

    feature_columns = [
        column for column in df.columns
        if column != "G3"
    ]

    input_values = {}

    with st.form("student_prediction_form"):
        student_name = st.text_input(
        "Student Name",
        placeholder="Enter student name"
        )

        student_email = st.text_input(
        "Email (Optional)",
        placeholder="Enter email address"
        )

        st.info(
            "The application uses G1 and G2 because "
            "this prediction scenario assumes earlier "
            "examination marks are available."
        )

        col1, col2 = st.columns(2)

        for index, column in enumerate(feature_columns):

            current_column = col1 if index % 2 == 0 else col2

            with current_column:

                if pd.api.types.is_numeric_dtype(df[column]):

                    minimum = float(df[column].min())
                    maximum = float(df[column].max())
                    median = float(df[column].median())

                    if minimum == maximum:
                        input_values[column] = minimum

                    elif pd.api.types.is_integer_dtype(df[column]):

                        input_values[column] = st.number_input(
                            column,
                            min_value=int(minimum),
                            max_value=int(maximum),
                            value=int(median),
                            step=1
                        )

                    else:

                        input_values[column] = st.number_input(
                            column,
                            min_value=minimum,
                            max_value=maximum,
                            value=median
                        )

                else:

                    options = sorted(
                        df[column].dropna().astype(str).unique()
                    )

                    input_values[column] = st.selectbox(
                        column,
                        options=options
                    )

        submitted = st.form_submit_button(
            "Predict Student Performance",
            use_container_width=True
        )

    if submitted:

        if not student_name.strip():
            st.error("Please enter the student's name.")
            return None

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        return input_df, student_name.strip(), student_email.strip()

    return None


# ==========================================
# 8. MAKE PREDICTIONS
# ==========================================

def make_predictions(input_df, student_name, student_email):

    classification_path = find_model(
        CLASSIFICATION_CANDIDATES
    )

    regression_path = find_model(
        REGRESSION_CANDIDATES
    )

    if classification_path is None:
        st.error(
            "No classification model found. "
            "Please train the classification models first."
        )
        return

    if regression_path is None:
        st.error(
            "No regression model found. "
            "Please train the regression models first."
        )
        return

    try:

        classification_model = load_model(
            str(classification_path)
        )

        regression_model = load_model(
            str(regression_path)
        )

        classification_prediction = (
            classification_model.predict(input_df)[0]
        )

        regression_prediction = (
            regression_model.predict(input_df)[0]
        )

        # Convert predicted class into readable label.
        predicted_class = CLASS_LABELS.get(
            int(classification_prediction),
            str(classification_prediction)
        )

        bounded_marks = float(
            np.clip(regression_prediction, 0, 20)
        )

        percentage = (bounded_marks / 20) * 100

        st.session_state["latest_prediction"] = {
            "Student Performance": predicted_class,
            "Predicted Marks": round(bounded_marks, 2),
            "Predicted Percentage": round(percentage, 2),
            "Prediction Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

        st.session_state.setdefault(
            "prediction_history", []
        )

        st.session_state["prediction_history"].append(
            st.session_state["latest_prediction"].copy()
        )

        show_prediction_results(
            predicted_class,
            bounded_marks,
            percentage
        )

        st.caption(
            f"Classification model: {classification_path.name}"
        )

        st.caption(
            f"Regression model: {regression_path.name}"
        )

    except Exception as error:

        st.error(f"Prediction failed: {error}")

# Save student information
    student_id = save_student(
        student_name,
        student_email
    )

    # Save prediction in database
    save_prediction(
        student_id=student_id,
        category=predicted_class,
        marks=bounded_marks,
        percentage=percentage,
        classification_model=classification_path.stem,
        regression_model=regression_path.stem
    )

    st.success("Student prediction saved successfully!")


# ==========================================
# 9. DISPLAY PREDICTIONS
# ==========================================

def show_prediction_results(
    predicted_class,
    marks,
    percentage
):

    st.divider()

    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Performance Category",
        predicted_class
    )

    col2.metric(
        "Predicted Final Marks",
        f"{marks:.2f} / 20"
    )

    col3.metric(
        "Predicted Percentage",
        f"{percentage:.2f}%"
    )

    st.subheader("Performance Overview")

    progress = percentage / 100

    st.progress(progress)

    if predicted_class == "Poor":
        st.warning(
            "The model predicts a Poor performance category. "
            "Additional academic support may be helpful."
        )

    elif predicted_class == "Average":
        st.info(
            "The model predicts an Average performance category."
        )

    elif predicted_class == "Good":
        st.success(
            "The model predicts a Good performance category."
        )

    else:
        st.success(
            "The model predicts an Excellent performance category."
        )

    st.caption(
        "These are estimates from a machine learning model, "
        "not guaranteed examination results."
    )
    st.subheader("Academic Improvement Suggestions")

    for recommendation in get_recommendations(predicted_class):

        st.write(f"✓ {recommendation}")


# ==========================================
# 10. HOME DASHBOARD
# ==========================================

def home_page(df):

    st.markdown(
        '<div class="main-title">'
        'Student Performance Prediction System'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Machine Learning Based Academic Performance Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset Records",
        len(df)
    )

    col2.metric(
        "Input Features",
        len(df.columns) - 1
    )

    col3.metric(
        "Prediction Categories",
        4
    )

    st.subheader("About This Project")

    st.write("""
    This project uses machine learning techniques to estimate
    student academic performance using demographic information,
    study habits, family background and previous examination marks.

    The system performs two types of prediction:

    - Classification: Predicts the student's performance category.
    - Regression: Estimates the student's final examination marks.
    """)

    st.subheader("Performance Categories")

    category_df = pd.DataFrame({
        "Category": [
            "Poor",
            "Average",
            "Good",
            "Excellent"
        ],
        "Final Marks": [
            "0–9",
            "10–11",
            "12–15",
            "16–20"
        ]
    })

    st.dataframe(
        category_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These performance categories are defined for this project."
    )


# ==========================================
# 11. PREDICTION PAGE
# ==========================================

def prediction_page(df):

    st.title("Student Performance Prediction")

    form_result = student_input_form(df)

    if form_result is not None:

        input_df, student_name, student_email = form_result

        make_predictions(
            input_df,
            student_name,
            student_email
        )


# ==========================================
# 12. MODEL COMPARISON PAGE
# ==========================================

def comparison_page():

    st.title("Model Performance Comparison")

    classification_path = (
        REPORT_DIR / "final_comparison" /
        "all_classification_comparison.csv"
    )

    regression_path = (
        REPORT_DIR / "final_comparison" /
        "all_regression_comparison.csv"
    )

    if classification_path.exists():

        st.subheader("Classification Models")

        classification_df = pd.read_csv(
            classification_path
        )

        st.dataframe(
            classification_df,
            use_container_width=True,
            hide_index=True
        )

        if "Test Accuracy" in classification_df.columns:

            plot_df = classification_df.dropna(
                subset=["Test Accuracy"]
            )

            if not plot_df.empty:

                fig = px.bar(
                    plot_df,
                    x="Model",
                    y="Test Accuracy",
                    color="Source",
                    title="Classification Test Accuracy"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    else:

        st.info(
            "Run the model comparison program to generate "
            "classification reports."
        )

    if regression_path.exists():

        st.subheader("Regression Models")

        regression_df = pd.read_csv(
            regression_path
        )

        st.dataframe(
            regression_df,
            use_container_width=True,
            hide_index=True
        )

        if "Test MAE" in regression_df.columns:

            plot_df = regression_df.dropna(
                subset=["Test MAE"]
            )

            if not plot_df.empty:

                fig = px.bar(
                    plot_df,
                    x="Model",
                    y="Test MAE",
                    color="Source",
                    title="Regression Test MAE"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    else:

        st.info(
            "Run the model comparison program to generate "
            "regression reports."
        )


# ==========================================
# 13. PREDICTION HISTORY
# ==========================================

def history_page():

    st.title("Student Prediction History")

    search_text = st.text_input(
        "Search by student name"
    )

    if search_text.strip():

        records = search_predictions(search_text)

    else:

        records = get_all_predictions()

    if not records:

        st.info("No student records found.")
        return

    history_df = pd.DataFrame(records)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download All Records",
        data=csv_data,
        file_name="student_prediction_records.csv",
        mime="text/csv"
    )
def analytics_page():

    st.title("Student Analytics Dashboard")

    stats = get_dashboard_statistics()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Predictions",
        stats["total_predictions"]
    )

    col2.metric(
        "Total Students",
        stats["total_students"]
    )

    col3.metric(
        "Average Predicted Marks",
        f"{stats['average_marks'] or 0:.2f}"
    )

    col4.metric(
        "Average Percentage",
        f"{stats['average_percentage'] or 0:.2f}%"
    )

    records = get_all_predictions()

    if not records:
        st.info("Make some predictions to see analytics.")
        return

    df = pd.DataFrame(records)

    st.subheader("Performance Category Distribution")

    category_counts = (
        df["performance_category"]
        .value_counts()
        .rename_axis("Category")
        .reset_index(name="Count")
    )

    fig = px.pie(
        category_counts,
        names="Category",
        values="Count",
        title="Predicted Student Categories",
        hole=0.4
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Predicted Marks Distribution")

    fig = px.histogram(
        df,
        x="predicted_marks",
        nbins=10,
        title="Distribution of Predicted Marks"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

def get_recommendations(category):

    recommendations = {
        "Poor": [
            "Create a daily study timetable.",
            "Focus on understanding basic concepts.",
            "Practice questions regularly.",
            "Ask teachers for help with difficult topics.",
            "Review mistakes from previous examinations."
        ],

        "Average": [
            "Increase daily revision time.",
            "Practice more application-based questions.",
            "Identify weak subjects and focus on them.",
            "Take regular mock tests."
        ],

        "Good": [
            "Maintain your current study routine.",
            "Practice advanced questions.",
            "Revise important topics regularly.",
            "Focus on improving examination accuracy."
        ],

        "Excellent": [
            "Maintain consistent academic performance.",
            "Explore advanced learning materials.",
            "Practice challenging problems.",
            "Continue revising regularly."
        ]
    }

    return recommendations.get(category, [])
# ==========================================
# 14. SIDEBAR NAVIGATION
# ==========================================

def main():
    initialize_database()
    apply_professional_design()

    st.sidebar.title("🎓 Student Predictor")

    st.sidebar.write(
        "Machine Learning Academic Analysis"
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Home",
            "Predict Performance",
            "Model Comparison",
            "Prediction History"
        ]
    )

    df = load_dataset()

    if page == "Home":
        home_page(df)

    elif page == "Predict Performance":
        prediction_page(df)

    elif page == "Model Comparison":
        comparison_page()

    elif page == "Prediction History":
        history_page()

    st.sidebar.divider()

    st.sidebar.caption(
        "Student Performance Prediction Project"
    )

def apply_professional_design():
    st.markdown("""
        <style>
        .main {
            background-color: #F8FAFC;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        h1, h2, h3 {
            color: #1E3A8A;
        }

        div[data-testid="stMetric"] {
            background-color: white;
            padding: 18px;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
        }

        div.stButton > button {
            background-color: #2563EB;
            color: white;
            border-radius: 8px;
            border: none;
            padding: 8px 18px;
        }

        div.stButton > button:hover {
            background-color: #1D4ED8;
            color: white;
        }
        </style>
    """, unsafe_allow_html=True)


def show_app_header():
    st.title("Student Performance Prediction System")

    st.caption(
        "Machine Learning Based Academic Performance Analysis"
    )

    st.divider()


# ==========================================
# 15. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        st.error(f"Application error: {error}")
