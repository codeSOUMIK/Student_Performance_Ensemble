
# Student Academic Performance Prediction

A machine learning-based application that predicts student academic performance using classification, regression, and ensemble learning.

## Project Overview

This project analyzes student information and predicts:

- Academic performance category
- Estimated final examination marks
- Estimated percentage

It also provides analytics, prediction history, SQLite storage, and downloadable PDF reports through a Streamlit application.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Plotly
- SQLite
- ReportLab
- Matplotlib and Seaborn

## Machine Learning Algorithms

### Classification
- Logistic Regression
- Random Forest
- SVM
- XGBoost
- Decision Tree
- KNN
- Gradient Boosting

### Regression
- Linear Regression
- Random Forest
- SVR
- XGBoost
- Decision Tree
- KNN
- Gradient Boosting

### Ensemble Learning
- Hard Voting
- Soft Voting
- Stacking Classifier
- Voting Regressor
- Stacking Regressor

## Dataset

UCI Student Performance Dataset

https://archive.ics.uci.edu/dataset/320/student+performance

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Student_Performance_Ensemble
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Train the models using your training scripts:

```bash
python -m src.classification
python -m src.regression
python -m src.ensemble
python -m src.hyperparameter_tuning
```

Launch the application:

```bash
streamlit run app.py
```

## Evaluation Metrics

Classification:
- Accuracy
- Precision
- Recall
- F1-score
- Balanced Accuracy

Regression:
- MAE
- RMSE
- R-squared

## Disclaimer

Predictions are machine learning estimates for educational analysis.
They are not guaranteed academic results.

## Author

Your Name

## License

Choose and add an appropriate open-source license if you intend
to distribute this project.
