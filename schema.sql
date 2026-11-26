-- =====================================================================
-- schema.sql
-- SQL schema for the AI-Based Real-Time Object Detection System
-- Database engine: SQLite 3
-- =====================================================================

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------
-- Table: users
-- Stores login credentials for the web application.
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT UNIQUE NOT NULL,
    password_hash   TEXT NOT NULL,
    email           TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ---------------------------------------------------------------------
-- Table: detections
-- Stores the history / results of every detection run
-- (image upload, video upload, or webcam capture).
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS detections (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id             INTEGER NOT NULL,
    file_name           TEXT NOT NULL,
    file_path           TEXT NOT NULL,
    output_path         TEXT,
    detection_type      TEXT NOT NULL CHECK (detection_type IN ('image', 'video', 'webcam')),
    objects_detected    TEXT,                 -- JSON array: [{"label": "laptop", "confidence": 0.92}, ...]
    object_count        INTEGER DEFAULT 0,
    avg_confidence      REAL DEFAULT 0,
    detection_date      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- Helpful indexes for the history / dashboard queries
CREATE INDEX IF NOT EXISTS idx_detections_user_id ON detections(user_id);
CREATE INDEX IF NOT EXISTS idx_detections_date ON detections(detection_date);
CREATE INDEX IF NOT EXISTS idx_detections_type ON detections(detection_type);

-- ---------------------------------------------------------------------
-- Seed a default administrator account.
-- Username: admin   Password: admin123  (hash generated via werkzeug)
-- NOTE: In production, change this password immediately after first login.
-- The actual hash is inserted programmatically by database.py -> init_db()
-- This INSERT is provided here for reference / manual DB setup only.
-- ---------------------------------------------------------------------
-- INSERT INTO users (username, password_hash, email)
-- VALUES ('admin', '<werkzeug-generated-hash>', 'admin@example.com');
