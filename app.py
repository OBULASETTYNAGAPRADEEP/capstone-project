"""
app.py
------
Main Flask application for the AI-Based Real-Time Object Detection System.

Run with:
    python app.py

Then open http://127.0.0.1:5000 in your browser.
Default login: username = admin, password = admin123
"""

import os
import io
import csv
import base64
import traceback
from functools import wraps
from datetime import datetime

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, redirect, url_for, session,
    flash, send_file, jsonify, send_from_directory, Response
)
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename

import database as db
from detect import (
    detect_image, detect_video, detect_frame_bytes,
    summarize_detections, DISPLAY_NAMES
)
from reid_system.pipeline import run_pipeline

# ---------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_IMAGE_DIR = os.path.join(BASE_DIR, "uploads", "images")
UPLOAD_VIDEO_DIR = os.path.join(BASE_DIR, "uploads", "videos")
OUTPUT_IMAGE_DIR = os.path.join(BASE_DIR, "outputs", "images")
OUTPUT_VIDEO_DIR = os.path.join(BASE_DIR, "outputs", "videos")
REID_OUTPUT_DIR = os.path.join(BASE_DIR, "reid_system", "outputs")

for d in [UPLOAD_IMAGE_DIR, UPLOAD_VIDEO_DIR, OUTPUT_IMAGE_DIR, OUTPUT_VIDEO_DIR]:
    os.makedirs(d, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max upload

ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg", "bmp", "webp"}
ALLOWED_VIDEO_EXT = {"mp4", "avi", "mov", "mkv", "webm"}


def allowed_file(filename, allowed_set):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_set


# ---------------------------------------------------------------------
# Auth decorator
# ---------------------------------------------------------------------
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login", next=request.path))
        return f(*args, **kwargs)
    return decorated


# ---------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------
@app.errorhandler(404)
def not_found(e):
    return render_template("error.html", code=404, message="Page not found."), 404


@app.errorhandler(413)
def too_large(e):
    return render_template("error.html", code=413, message="Uploaded file is too large (max 200MB)."), 413


@app.errorhandler(500)
def server_error(e):
    traceback.print_exc()
    return render_template("error.html", code=500, message="Internal server error. Please try again."), 500


# ---------------------------------------------------------------------
# Public pages
# ---------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        # In a production system this would send an email / save to DB.
        flash("Thank you for your message! We will get back to you soon.", "success")
        return redirect(url_for("contact"))
    return render_template("contact.html")


# ---------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = db.get_user_by_username(username)
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            flash(f"Welcome back, {user['username']}!", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("dashboard"))
        else:
            flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        email = request.form.get("email", "").strip()

        if not username or not password:
            flash("Username and password are required.", "danger")
        elif db.create_user(username, password, email):
            flash("Account created successfully. Please log in.", "success")
            return redirect(url_for("login"))
        else:
            flash("Username already exists. Choose another one.", "danger")

    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    stats = db.get_statistics(user_id=session["user_id"])
    recent = db.get_history(user_id=session["user_id"], limit=5)
    return render_template("dashboard.html", stats=stats, recent=recent,
                            display_names=DISPLAY_NAMES)


@app.route("/statistics")
@login_required
def statistics():
    stats = db.get_statistics(user_id=session["user_id"])
    global_stats = db.get_statistics()
    return render_template("statistics.html", stats=stats, global_stats=global_stats,
                            display_names=DISPLAY_NAMES)


# ---------------------------------------------------------------------
# Image detection
# ---------------------------------------------------------------------
@app.route("/upload/image", methods=["GET", "POST"])
@login_required
def upload_image():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("No file selected.", "danger")
            return redirect(request.url)

        if not allowed_file(file.filename, ALLOWED_IMAGE_EXT):
            flash("Unsupported image format. Use PNG, JPG, JPEG, BMP or WEBP.", "danger")
            return redirect(request.url)

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = secure_filename(f"{timestamp}_{file.filename}")
            input_path = os.path.join(UPLOAD_IMAGE_DIR, filename)
            file.save(input_path)

            output_filename = f"detected_{filename}"
            output_path = os.path.join(OUTPUT_IMAGE_DIR, output_filename)

            detections, elapsed = detect_image(input_path, output_path)
            count, avg_conf = summarize_detections(detections)

            detection_id = db.insert_detection(
                user_id=session["user_id"],
                file_name=filename,
                file_path=input_path,
                output_path=output_path,
                detection_type="image",
                objects_detected=detections,
                object_count=count,
                avg_confidence=avg_conf
            )

            flash(f"Detection complete: {count} object(s) found in {elapsed:.2f}s.", "success")
            return redirect(url_for("result", detection_id=detection_id))

        except Exception as e:
            traceback.print_exc()
            flash(f"Error processing image: {e}", "danger")
            return redirect(request.url)

    return render_template("upload_image.html")


# ---------------------------------------------------------------------
# Video detection
# ---------------------------------------------------------------------
@app.route("/upload/video", methods=["GET", "POST"])
@login_required
def upload_video():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("No file selected.", "danger")
            return redirect(request.url)

        if not allowed_file(file.filename, ALLOWED_VIDEO_EXT):
            flash("Unsupported video format. Use MP4, AVI, MOV, MKV or WEBM.", "danger")
            return redirect(request.url)

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = secure_filename(f"{timestamp}_{file.filename}")
            input_path = os.path.join(UPLOAD_VIDEO_DIR, filename)
            file.save(input_path)

            output_filename = f"detected_{os.path.splitext(filename)[0]}.mp4"
            output_path = os.path.join(OUTPUT_VIDEO_DIR, output_filename)

            detections, elapsed, frame_count = detect_video(
                input_path, output_path, frame_skip=3
            )
            count, avg_conf = summarize_detections(detections)

            detection_id = db.insert_detection(
                user_id=session["user_id"],
                file_name=filename,
                file_path=input_path,
                output_path=output_path,
                detection_type="video",
                objects_detected=detections,
                object_count=count,
                avg_confidence=avg_conf
            )

            flash(f"Video processed: {frame_count} frames, {count} object detections "
                  f"in {elapsed:.2f}s.", "success")
            return redirect(url_for("result", detection_id=detection_id))

        except Exception as e:
            traceback.print_exc()
            flash(f"Error processing video: {e}", "danger")
            return redirect(request.url)

    return render_template("upload_video.html")


# ---------------------------------------------------------------------
# Re-Identification: detection -> tracking -> embeddings -> Recall@K/mAP
# ---------------------------------------------------------------------
@app.route("/reid", methods=["GET", "POST"])
@login_required
def reid():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("No file selected.", "danger")
            return redirect(request.url)

        if not allowed_file(file.filename, ALLOWED_VIDEO_EXT):
            flash("Unsupported video format. Use MP4, AVI, MOV, MKV or WEBM.", "danger")
            return redirect(request.url)

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = secure_filename(f"{timestamp}_{file.filename}")
            input_path = os.path.join(UPLOAD_VIDEO_DIR, filename)
            file.save(input_path)

            metrics = run_pipeline(input_path, out_dir=REID_OUTPUT_DIR)
            flash(f"Re-ID pipeline complete: {metrics['unique_tracks']} tracks, "
                  f"Recall@1 = {metrics['recall_at_k'].get('1', 0) * 100:.1f}%, "
                  f"mAP = {metrics['map_reid'] * 100:.1f}%.", "success")
            return redirect(url_for("reid_results"))

        except Exception as e:
            traceback.print_exc()
            flash(f"Error running re-ID pipeline: {e}", "danger")
            return redirect(request.url)

    return render_template("reid.html")


@app.route("/reid/results")
@login_required
def reid_results():
    metrics_path = os.path.join(REID_OUTPUT_DIR, "metrics.json")
    metrics = None
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            import json
            metrics = json.load(f)
    graphs_dir = os.path.join(REID_OUTPUT_DIR, "graphs")
    graphs = sorted(os.listdir(graphs_dir)) if os.path.isdir(graphs_dir) else []
    return render_template("reid_results.html", metrics=metrics, graphs=graphs)


@app.route("/reid/graphs/<path:filename>")
@login_required
def reid_graph(filename):
    return send_from_directory(os.path.join(REID_OUTPUT_DIR, "graphs"), filename)


# ---------------------------------------------------------------------
# Webcam detection (browser captures frames via JS canvas, sends to server)
# ---------------------------------------------------------------------
@app.route("/webcam")
@login_required
def webcam():
    return render_template("webcam.html")


@app.route("/webcam_detect", methods=["POST"])
@login_required
def webcam_detect():
    """
    Accepts a JSON payload: { "image": "data:image/jpeg;base64,..." }
    Returns JSON: { "image": "data:image/jpeg;base64,...", "detections": [...] }
    """
    try:
        data = request.get_json(force=True)
        image_data = data.get("image", "")
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Could not decode image"}), 400

        annotated, detections = detect_frame_bytes(frame)

        _, buffer = cv2.imencode(".jpg", annotated)
        encoded = base64.b64encode(buffer).decode("utf-8")

        return jsonify({
            "image": f"data:image/jpeg;base64,{encoded}",
            "detections": detections,
            "count": len(detections)
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/webcam_save", methods=["POST"])
@login_required
def webcam_save():
    """Save a captured webcam frame + its detections to the database/history."""
    try:
        data = request.get_json(force=True)
        image_data = data.get("image", "")
        detections = data.get("detections", [])
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"webcam_{timestamp}.jpg"
        output_path = os.path.join(OUTPUT_IMAGE_DIR, filename)
        cv2.imwrite(output_path, frame)

        count, avg_conf = summarize_detections(detections)

        detection_id = db.insert_detection(
            user_id=session["user_id"],
            file_name=filename,
            file_path=output_path,
            output_path=output_path,
            detection_type="webcam",
            objects_detected=detections,
            object_count=count,
            avg_confidence=avg_conf
        )
        return jsonify({"success": True, "detection_id": detection_id})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------
# Detection result / history
# ---------------------------------------------------------------------
@app.route("/result/<int:detection_id>")
@login_required
def result(detection_id):
    detection = db.get_detection_by_id(detection_id)
    if not detection:
        flash("Detection record not found.", "danger")
        return redirect(url_for("history"))

    import json
    objects = json.loads(detection["objects_detected"]) if detection["objects_detected"] else []

    # Per-class confidence aggregation for the results chart: average +
    # count per class, plus the raw list for a per-detection bar chart.
    class_totals = {}
    for obj in objects:
        label = obj.get("display_name") or DISPLAY_NAMES.get(obj["label"], obj["label"])
        entry = class_totals.setdefault(label, {"sum": 0.0, "count": 0})
        entry["sum"] += obj["confidence"]
        entry["count"] += 1
    class_stats = [
        {"label": label, "avg_confidence": round((v["sum"] / v["count"]) * 100, 1), "count": v["count"]}
        for label, v in class_totals.items()
    ]

    return render_template("result.html", detection=detection, objects=objects,
                            display_names=DISPLAY_NAMES, class_stats=class_stats)


@app.route("/history")
@login_required
def history():
    records = db.get_history(user_id=session["user_id"])
    return render_template("history.html", records=records)


@app.route("/history/export")
@login_required
def export_history():
    records = db.get_history(user_id=session["user_id"])

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "File Name", "Type", "Object Count",
                      "Avg Confidence", "Detection Date", "Output Path"])
    for r in records:
        writer.writerow([
            r["id"], r["file_name"], r["detection_type"], r["object_count"],
            r["avg_confidence"], r["detection_date"], r["output_path"]
        ])

    mem = io.BytesIO()
    mem.write(output.getvalue().encode("utf-8"))
    mem.seek(0)
    output.close()

    return send_file(
        mem, mimetype="text/csv", as_attachment=True,
        download_name=f"detection_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )


@app.route("/history/delete/<int:detection_id>", methods=["POST"])
@login_required
def delete_history(detection_id):
    db.delete_detection(detection_id)
    flash("Detection record deleted.", "info")
    return redirect(url_for("history"))


# ---------------------------------------------------------------------
# File serving (uploaded originals + annotated outputs) & downloads
# ---------------------------------------------------------------------
@app.route("/outputs/images/<path:filename>")
@login_required
def serve_output_image(filename):
    return send_from_directory(OUTPUT_IMAGE_DIR, filename)


@app.route("/outputs/videos/<path:filename>")
@login_required
def serve_output_video(filename):
    return send_from_directory(OUTPUT_VIDEO_DIR, filename)


@app.route("/uploads/images/<path:filename>")
@login_required
def serve_upload_image(filename):
    return send_from_directory(UPLOAD_IMAGE_DIR, filename)


@app.route("/download/<detection_type>/<path:filename>")
@login_required
def download_result(detection_type, filename):
    directory = OUTPUT_IMAGE_DIR if detection_type == "image" else OUTPUT_VIDEO_DIR
    return send_from_directory(directory, filename, as_attachment=True)


# ---------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------
if __name__ == "__main__":
    db.init_db()
    print("=" * 70)
    print(" AI Object Detection System")
    print(" Default login -> username: admin | password: admin123")
    print(" Visit: http://127.0.0.1:5000")
    print("=" * 70)
    app.run(debug=True, host="127.0.0.1", port=5000)
