"""
database.py
------------
Handles all SQLite database operations for the AI Object Detection System.

Responsibilities:
    * Create the SQLite database and required tables if they do not exist.
    * Provide helper functions to insert / fetch users.
    * Provide helper functions to insert / fetch detection history records.
    * Provide helper functions used for the statistics / dashboard pages.

The database file (object_detection.db) is created automatically the first
time this module is imported / run.
"""

import sqlite3
import os
import json
from datetime import datetime
from werkzeug.security import generate_password_hash

DB_NAME = "object_detection.db"
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), DB_NAME)


def get_connection():
    """Return a new SQLite connection with row factory set to dict-like rows."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """
    Create all required tables if they don't already exist and seed a
    default admin user (username: admin, password: admin123).
    """
    conn = get_connection()
    cur = conn.cursor()

    # ---------------- USERS TABLE ----------------
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            email TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ---------------- DETECTIONS TABLE ----------------
    cur.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            output_path TEXT,
            detection_type TEXT NOT NULL,           -- 'image', 'video', or 'webcam'
            objects_detected TEXT,                   -- JSON encoded list of {label, confidence}
            object_count INTEGER DEFAULT 0,
            avg_confidence REAL DEFAULT 0,
            detection_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    """)

    conn.commit()

    # ---------------- SEED DEFAULT ADMIN USER ----------------
    cur.execute("SELECT COUNT(*) as cnt FROM users")
    if cur.fetchone()["cnt"] == 0:
        cur.execute(
            "INSERT INTO users (username, password_hash, email) VALUES (?, ?, ?)",
            ("admin", generate_password_hash("admin123"), "admin@example.com")
        )
        conn.commit()

    conn.close()


# =========================================================
# USER HELPERS
# =========================================================
def get_user_by_username(username):
    conn = get_connection()
    user = conn.execute(
        "SELECT * FROM users WHERE username = ?", (username,)
    ).fetchone()
    conn.close()
    return user


def create_user(username, password, email=None):
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO users (username, password_hash, email) VALUES (?, ?, ?)",
            (username, generate_password_hash(password), email)
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


# =========================================================
# DETECTION HELPERS
# =========================================================
def insert_detection(user_id, file_name, file_path, output_path,
                      detection_type, objects_detected, object_count, avg_confidence):
    """
    Insert a detection record into the database.
    `objects_detected` should be a python list -> stored as JSON text.
    """
    conn = get_connection()
    conn.execute("""
        INSERT INTO detections
            (user_id, file_name, file_path, output_path, detection_type,
             objects_detected, object_count, avg_confidence, detection_date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id, file_name, file_path, output_path, detection_type,
        json.dumps(objects_detected), object_count, avg_confidence,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    new_id = conn.execute("SELECT last_insert_rowid() as id").fetchone()["id"]
    conn.close()
    return new_id


def get_history(user_id=None, limit=None):
    """Fetch detection history, optionally filtered by user and limited in count."""
    conn = get_connection()
    query = "SELECT * FROM detections"
    params = []
    if user_id is not None:
        query += " WHERE user_id = ?"
        params.append(user_id)
    query += " ORDER BY detection_date DESC"
    if limit:
        query += " LIMIT ?"
        params.append(limit)
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return rows


def get_detection_by_id(detection_id):
    conn = get_connection()
    row = conn.execute("SELECT * FROM detections WHERE id = ?", (detection_id,)).fetchone()
    conn.close()
    return row


def delete_detection(detection_id):
    conn = get_connection()
    conn.execute("DELETE FROM detections WHERE id = ?", (detection_id,))
    conn.commit()
    conn.close()


def get_statistics(user_id=None):
    """Return aggregate statistics used on the dashboard / statistics page."""
    conn = get_connection()
    base = "FROM detections"
    params = []
    if user_id is not None:
        base += " WHERE user_id = ?"
        params.append(user_id)

    total_detections = conn.execute(f"SELECT COUNT(*) as c {base}", params).fetchone()["c"]
    total_objects = conn.execute(f"SELECT SUM(object_count) as c {base}", params).fetchone()["c"] or 0
    avg_conf_row = conn.execute(f"SELECT AVG(avg_confidence) as c {base}", params).fetchone()["c"]
    avg_conf = round(avg_conf_row, 2) if avg_conf_row else 0

    images = conn.execute(
        f"SELECT COUNT(*) as c {base}" + (" AND" if user_id is not None else " WHERE") + " detection_type='image'",
        params
    ).fetchone()["c"]
    videos = conn.execute(
        f"SELECT COUNT(*) as c {base}" + (" AND" if user_id is not None else " WHERE") + " detection_type='video'",
        params
    ).fetchone()["c"]
    webcam = conn.execute(
        f"SELECT COUNT(*) as c {base}" + (" AND" if user_id is not None else " WHERE") + " detection_type='webcam'",
        params
    ).fetchone()["c"]

    # Per-class counts (laptop / cell phone / bottle)
    rows = conn.execute(f"SELECT objects_detected {base}", params).fetchall()
    class_counts = {"laptop": 0, "cell phone": 0, "bottle": 0}
    for row in rows:
        try:
            objs = json.loads(row["objects_detected"]) if row["objects_detected"] else []
            for o in objs:
                label = o.get("label", "").lower()
                if label in class_counts:
                    class_counts[label] += 1
        except (json.JSONDecodeError, TypeError):
            continue

    conn.close()
    return {
        "total_detections": total_detections,
        "total_objects": int(total_objects),
        "avg_confidence": avg_conf,
        "images": images,
        "videos": videos,
        "webcam": webcam,
        "class_counts": class_counts
    }


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at: {DB_PATH}")
