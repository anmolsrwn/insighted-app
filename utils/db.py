"""
InsightEd — SQLite Database Utilities
Handles all read/write operations for prediction history.
"""

import os
import sqlite3
import pandas as pd
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "students.db")


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    """Create tables if they don't exist."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id  TEXT NOT NULL,
                batch_id    TEXT NOT NULL,
                risk_score  REAL NOT NULL,
                risk_tier   TEXT NOT NULL,
                threshold   REAL NOT NULL,
                timestamp   TEXT NOT NULL,
                uploaded_by TEXT NOT NULL,
                notes       TEXT DEFAULT ''
            )
        """)
        conn.commit()


def save_predictions(results_df: pd.DataFrame, batch_id: str, username: str, threshold: float):
    """
    Insert a batch of predictions into the DB.
    results_df must have columns: student_id, risk_score, risk_tier
    """
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for _, row in results_df.iterrows():
        rows.append((
            str(row["student_id"]),
            batch_id,
            float(row["risk_score"]),
            str(row["risk_tier"]),
            float(threshold),
            now,
            username,
            ""
        ))
    with get_connection() as conn:
        conn.executemany("""
            INSERT INTO prediction_history
                (student_id, batch_id, risk_score, risk_tier, threshold, timestamp, uploaded_by, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)
        conn.commit()


def get_history(student_id: str = None, username: str = None, admin: bool = False) -> pd.DataFrame:
    """
    Retrieve prediction history.
    - admin=True returns all records.
    - admin=False + username filters by uploader.
    - student_id filters further by student.
    """
    query = "SELECT * FROM prediction_history"
    params = []

    conditions = []
    if not admin and username:
        conditions.append("uploaded_by = ?")
        params.append(username)
    if student_id:
        conditions.append("student_id = ?")
        params.append(student_id)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY timestamp DESC"
    with get_connection() as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def get_batch_summary(admin: bool = False, username: str = None) -> pd.DataFrame:
    """Return per-batch summary: batch_id, upload time, uploader, counts per tier."""
    query = """
        SELECT
            batch_id,
            uploaded_by,
            MIN(timestamp) as upload_time,
            COUNT(*) as total_students,
            SUM(CASE WHEN risk_tier = 'High' THEN 1 ELSE 0 END) as high_risk,
            SUM(CASE WHEN risk_tier = 'Medium' THEN 1 ELSE 0 END) as medium_risk,
            SUM(CASE WHEN risk_tier = 'Low' THEN 1 ELSE 0 END) as low_risk,
            AVG(risk_score) as avg_risk_score
        FROM prediction_history
    """
    params = []
    if not admin and username:
        query += " WHERE uploaded_by = ?"
        params.append(username)

    query += " GROUP BY batch_id ORDER BY upload_time DESC"
    with get_connection() as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def update_notes(record_id: int, notes: str):
    """Update counselor notes for a specific prediction record."""
    with get_connection() as conn:
        conn.execute("UPDATE prediction_history SET notes = ? WHERE id = ?", (notes, record_id))
        conn.commit()

