
# src/database.py

import sqlite3
from pathlib import Path
from datetime import datetime


# ==========================================
# 1. DATABASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATABASE_DIR = BASE_DIR / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "student_performance.db"


# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

def get_connection():

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# ==========================================
# 3. CREATE DATABASE TABLES
# ==========================================

def initialize_database():

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                student_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                email TEXT,
                created_at TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                performance_category TEXT NOT NULL,
                predicted_marks REAL NOT NULL,
                predicted_percentage REAL NOT NULL,
                classification_model TEXT,
                regression_model TEXT,
                created_at TEXT NOT NULL,

                FOREIGN KEY(student_id)
                REFERENCES students(student_id)
            )
        """)

        connection.commit()


# ==========================================
# 4. SAVE STUDENT
# ==========================================

def save_student(student_name, email=None):

    if not student_name or not student_name.strip():
        raise ValueError("Student name is required.")

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO students (
                student_name,
                email,
                created_at
            )
            VALUES (?, ?, ?)
        """, (
            student_name.strip(),
            email.strip() if email else None,
            datetime.now().isoformat(timespec="seconds")
        ))

        return cursor.lastrowid


# ==========================================
# 5. SAVE PREDICTION
# ==========================================

def save_prediction(
    student_id,
    category,
    marks,
    percentage,
    classification_model,
    regression_model
):

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO predictions (
                student_id,
                performance_category,
                predicted_marks,
                predicted_percentage,
                classification_model,
                regression_model,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            category,
            float(marks),
            float(percentage),
            classification_model,
            regression_model,
            datetime.now().isoformat(timespec="seconds")
        ))

        return cursor.lastrowid


# ==========================================
# 6. GET ALL PREDICTIONS
# ==========================================

def get_all_predictions():

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                p.prediction_id,
                s.student_name,
                s.email,
                p.performance_category,
                p.predicted_marks,
                p.predicted_percentage,
                p.classification_model,
                p.regression_model,
                p.created_at

            FROM predictions p

            JOIN students s
            ON p.student_id = s.student_id

            ORDER BY p.prediction_id DESC
        """)

        return [dict(row) for row in cursor.fetchall()]


# ==========================================
# 7. SEARCH STUDENTS
# ==========================================

def search_predictions(search_text):

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                p.prediction_id,
                s.student_name,
                s.email,
                p.performance_category,
                p.predicted_marks,
                p.predicted_percentage,
                p.created_at

            FROM predictions p

            JOIN students s
            ON p.student_id = s.student_id

            WHERE s.student_name LIKE ?

            ORDER BY p.prediction_id DESC
        """, (f"%{search_text}%",))

        return [dict(row) for row in cursor.fetchall()]


# ==========================================
# 8. GET DASHBOARD STATISTICS
# ==========================================

def get_dashboard_statistics():

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) AS total_predictions,
                COUNT(DISTINCT student_id) AS total_students,
                AVG(predicted_marks) AS average_marks,
                AVG(predicted_percentage) AS average_percentage

            FROM predictions
        """)

        result = cursor.fetchone()

        return dict(result)


# ==========================================
# 9. DELETE PREDICTION
# ==========================================

def delete_prediction(prediction_id):

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute("""
            DELETE FROM predictions
            WHERE prediction_id = ?
        """, (prediction_id,))

        return cursor.rowcount > 0


# ==========================================
# 10. INITIALIZE DATABASE
# ==========================================

if __name__ == "__main__":

    initialize_database()

    print("Database initialized successfully!")
    print("Database location:", DATABASE_PATH)
