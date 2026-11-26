# AI-Based Real-Time Object Detection System
### Laptop | Mobile Phone | Water Bottle Detector

A full-stack, production-style web application that detects **laptops**,
**mobile phones**, and **water bottles** in uploaded images, uploaded
videos, and live webcam streams using **YOLOv11 (or YOLOv8)**, **OpenCV**,
**Flask**, and **SQLite**.

Built as a final-year engineering project demonstrating computer vision +
full-stack web development integration.

---

## 1. Features

| # | Feature |
|---|---------|
| 1 | User authentication (login / register / logout) |
| 2 | Dashboard with live stats |
| 3 | Upload image detection |
| 4 | Upload video detection |
| 5 | Live webcam detection (browser-based) |
| 6 | Bounding boxes drawn on detections |
| 7 | Confidence score displayed per object |
| 8 | Detection history (per user) |
| 9 | Download annotated detection results |
| 10 | Dark mode UI (toggle, persisted) |
| 11 | Fully responsive design (Bootstrap 5) |
| 12 | Model statistics page |
| 13 | Detection object counters |
| 14 | Sortable detection history table |
| 15 | Export history to CSV |
| 16 | Upload progress bar (image & video) |
| 17 | Centralized error handling (404 / 413 / 500) |
| 18 | Loading animation / overlay during processing |

---

## 2. Technology Stack

**Frontend:** HTML5, CSS3, JavaScript, Bootstrap 5, Bootstrap Icons
**Backend:** Python 3.10+, Flask
**AI / Computer Vision:** YOLOv11n (fallback YOLOv8n) via Ultralytics, OpenCV, NumPy
**Database:** SQLite (via Python's built-in `sqlite3` module)

---

## 3. Folder Structure

```
object_detection_system/
│
├── app.py                 # Main Flask application (routes, auth, uploads)
├── train.py                # YOLO training script (fine-tune on custom dataset)
├── detect.py               # Core detection engine (image/video/frame inference)
├── webcam.py                # Standalone local webcam detection (OpenCV window)
├── database.py               # SQLite schema creation + helper functions
├── schema.sql                # Raw SQL schema (reference / manual setup)
├── requirements.txt
├── README.md
│
├── models/                   # (reserved) exported / alternative model formats
├── datasets/                  # Training dataset + data.yaml config
│   ├── data.yaml
│   ├── train/images, train/labels
│   ├── valid/images, valid/labels
│   └── test/images,  test/labels
│
├── uploads/                   # User-uploaded originals
│   ├── images/
│   └── videos/
├── outputs/                    # Annotated detection results
│   ├── images/
│   └── videos/
│
├── static/
│   ├── css/style.css            # Dark mode + responsive styling
│   ├── js/main.js                # Theme toggle + loading overlay helpers
│   └── images/
│
├── templates/
│   ├── base.html                  # Shared layout (navbar, footer, dark mode)
│   ├── index.html                  # Home page
│   ├── login.html / register.html   # Auth pages
│   ├── dashboard.html                # Dashboard
│   ├── upload_image.html / upload_video.html
│   ├── webcam.html                    # Live webcam detection
│   ├── history.html                    # Detection history table
│   ├── result.html                      # Single detection result view
│   ├── statistics.html                   # Model / usage statistics
│   ├── about.html / contact.html
│   └── error.html
│
├── runs/                        # Ultralytics training run outputs
├── weights/                      # Model checkpoints (yolo11n.pt / best.pt)
└── sample_images/                 # Sample test images
```

---

## 4. Installation & Setup

### Step 1 — Clone / extract the project
```bash
cd object_detection_system
```

### Step 2 — Create a virtual environment (recommended)

> ⚠️ **Windows users — use Python 3.11 or 3.12.** Python 3.13/3.14 are too
> new for `numpy`, `opencv-python`, and `torch` to have prebuilt wheels on
> many systems yet. If you don't have 3.11/3.12, install it from
> https://www.python.org/downloads/ (check "Add to PATH" during install),
> then use the `py` launcher to target it specifically:
> ```powershell
> py -3.11 -m venv venv
> venv\Scripts\activate
> ```

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

#### Troubleshooting: `numpy` fails to build ("Unknown compiler", meson error)
This means pip is trying to **compile numpy from source** because no
prebuilt wheel exists for your Python version — almost always caused by
running **Python 3.13+**. Fix:
```powershell
python --version                     # check your version
py -3.11 -m venv venv                # create a venv with Python 3.11 instead
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```
Do **not** try to fix this by installing Visual Studio Build Tools — it's
unnecessary once you're on 3.11/3.12, since prebuilt wheels install in
seconds with no compilation.

> **Note:** `ultralytics` will pull in PyTorch automatically. The first time
> you run the app, it will auto-download the pretrained `yolo11n.pt`
> checkpoint (~5-6 MB) into the `weights/` folder if it isn't already there.
> If YOLOv11 isn't available in your installed `ultralytics` version, the
> code automatically falls back to `yolov8n.pt`.

### Step 4 — Initialize the database (optional — done automatically on first run)
```bash
python database.py
```
This creates `object_detection.db` with the `users` and `detections`
tables, and seeds a default admin account.

### Step 5 — Run the application
```bash
python app.py
```

Open your browser at: **http://127.0.0.1:5000**

**Default login:**
```
Username: admin
Password: admin123
```

---

## 5. Using the App

1. **Login** using the default admin account (or register a new account).
2. **Dashboard** — view detection counters and recent activity.
3. **Image Detection** — drag & drop or browse an image, click "Detect
   Objects". Bounding boxes, labels, and confidence scores are drawn
   automatically and the result is saved to your history.
4. **Video Detection** — upload a video file; it is processed frame-by-frame
   and an annotated output video is generated (download link provided).
5. **Live Webcam** — click "Start Camera" to run real-time detection
   directly in the browser (frames are streamed to the server for
   inference and the annotated frame is streamed back). Click "Save Frame
   to History" to store a snapshot.
6. **History** — view all past detections, open individual results, delete
   records, or **Export to CSV**.
7. **Statistics** — view per-class detection counts and model metadata.

---

## 6. Why It Works Out-of-the-Box (No Training Required)

The pretrained YOLOv11n / YOLOv8n checkpoints are trained on the full
**COCO dataset**, which already includes `laptop`, `cell phone`, and
`bottle` as native classes. `detect.py` filters the raw model output down
to only these 3 classes (see `TARGET_CLASSES` in `detect.py`), so the
system is fully functional immediately after installation — no GPU or
custom dataset required.

## 7. Training Your Own Custom Model (Optional, for higher accuracy)

If you want to fine-tune the model on your own curated dataset (e.g. from
Roboflow Universe) for improved accuracy in your specific environment:

1. Collect / download a dataset with `laptop`, `cell phone`, and `bottle`
   annotations in YOLO format and place images/labels into:
   ```
   datasets/train/images,  datasets/train/labels
   datasets/valid/images,  datasets/valid/labels
   datasets/test/images,   datasets/test/labels
   ```
2. Review / edit `datasets/data.yaml` to match your class order.
3. Run training:
   ```bash
   python train.py --data datasets/data.yaml --epochs 50 --imgsz 640 --batch 8
   ```
4. The best weights are automatically copied to `weights/best.pt`, which
   `detect.py` will prefer over the base pretrained model on the next run.

### Recommended public datasets
- **Roboflow Universe** — https://universe.roboflow.com (search "laptop
  phone bottle detection" — many pre-annotated YOLO-format datasets)
- **COCO 2017** — https://cocodataset.org (classes: `laptop`, `cell phone`,
  `bottle`)
- **Open Images V7** — https://storage.googleapis.com/openimages/web/index.html

---

## 8. Database Schema

See `schema.sql` for the full raw SQL. Summary:

**`users`**
| Column | Type | Notes |
|---|---|---|
| id | INTEGER PK | auto-increment |
| username | TEXT UNIQUE | |
| password_hash | TEXT | werkzeug-hashed |
| email | TEXT | optional |
| created_at | TIMESTAMP | |

**`detections`**
| Column | Type | Notes |
|---|---|---|
| id | INTEGER PK | auto-increment |
| user_id | INTEGER FK → users.id | |
| file_name | TEXT | |
| file_path | TEXT | original upload path |
| output_path | TEXT | annotated result path |
| detection_type | TEXT | 'image' / 'video' / 'webcam' |
| objects_detected | TEXT (JSON) | `[{"label","display_name","confidence","bbox"}]` |
| object_count | INTEGER | |
| avg_confidence | REAL | |
| detection_date | TIMESTAMP | |

---

## 9. API / Route Summary

| Route | Method | Description |
|---|---|---|
| `/` | GET | Home page |
| `/login`, `/register`, `/logout` | GET/POST | Auth |
| `/dashboard` | GET | User dashboard |
| `/statistics` | GET | Model & usage stats |
| `/upload/image` | GET/POST | Image detection |
| `/upload/video` | GET/POST | Video detection |
| `/webcam` | GET | Live webcam page |
| `/webcam_detect` | POST (AJAX) | Single-frame inference (JSON in/out) |
| `/webcam_save` | POST (AJAX) | Save a webcam frame to history |
| `/history` | GET | Detection history table |
| `/history/export` | GET | Download history as CSV |
| `/history/delete/<id>` | POST | Delete a history record |
| `/result/<id>` | GET | View a single detection result |
| `/download/<type>/<file>` | GET | Download annotated result file |

---

## 10. Error Handling

- File-type and file-size validation on all uploads (max 200MB).
- Try/except blocks around all model inference and file I/O with
  user-friendly flash messages.
- Custom error pages for `404`, `413` (payload too large), and `500`.
- Client-side JS validation + progress bars for a smoother UX.

---

## 11. Deployment Instructions

### Local (development)
```bash
python app.py
```

### Production (recommended)
1. Use a production WSGI server such as **Gunicorn** (Linux/macOS) or
   **Waitress** (Windows):
   ```bash
   pip install gunicorn
   gunicorn -w 2 -b 0.0.0.0:8000 app:app
   ```
2. Set a strong `SECRET_KEY` environment variable:
   ```bash
   export SECRET_KEY="your-random-secret-key"
   ```
3. Put Flask behind a reverse proxy (Nginx / Apache) for TLS termination
   and static file serving.
4. Disable Flask debug mode (`app.run(debug=False, ...)`) in `app.py`.
5. For GPU-accelerated inference, install the CUDA-enabled build of
   PyTorch matching your GPU/driver before installing `ultralytics`.
6. Consider using a process manager (systemd, supervisor, or Docker) to
   keep the app running and auto-restart on failure.

### Docker (optional)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["python", "app.py"]
```

---

## 12. Notes & Limitations

- Video processing runs on CPU by default and can be slow for long videos;
  a GPU-enabled PyTorch install is recommended for faster throughput.
- The live webcam feature relies on the browser's `getUserMedia` API and
  requires the site to be served over `localhost` or HTTPS in most
  browsers.
- The default confidence threshold is `0.35` (adjustable in `detect.py`
  via `CONFIDENCE_THRESHOLD`).

---

## 13. License
This project is provided for educational purposes as a final-year
engineering project template. Pretrained YOLO weights are provided by
Ultralytics under the AGPL-3.0 license — review their license before
commercial use.

---

## Re-Identification module (`reid_system/`)

Added on top of the base detection app: a full campus-CCTV **object
re-identification** pipeline, reachable from the **Re-ID** nav link.

```
CCTV video -> detection -> multi-object tracking -> per-track crops
           -> deep visual embeddings (DINOv2 / CLIP) -> gallery/query
           re-identification matching -> Recall@K & mAP -> graphs
```

- `reid_system/detection/detector.py` -- `YOLODetector` (real YOLOv11, uses
  the same `weights/yolo11s.pt`) + a dependency-light `ClassicalDetector`
  fallback (HOG person detector + MOG2 motion proposals) that auto-activates
  if `ultralytics` isn't importable.
- `reid_system/tracking/tracker.py` -- `SortTracker`: real Kalman filter +
  Hungarian IoU assignment (SORT algorithm), plus `ByteTrackWrapper` for
  when `ultralytics` is available.
- `reid_system/embeddings/embedder.py` -- `DINOv2Embedder` / `CLIPEmbedder`
  (real `torch.hub` / `open_clip` code) + a `ClassicalEmbedder` fallback
  (HOG shape + HSV color histogram) so the pipeline always produces real
  vectors, even without GPU/internet access to pretrained weights.
- `reid_system/reid/matcher.py` -- cosine similarity, **Recall@K**, re-ID **mAP**.
- `reid_system/evaluation/detection_map.py` -- standard COCO/VOC-style
  detection **mAP** (11-point interpolated PR curve).
- `reid_system/evaluation/validate_map.py` -- validates the mAP
  implementation against a synthetic labeled scene (the campus footage
  itself has no ground-truth boxes, so this keeps the metric honest
  instead of scoring a detector against its own output).
- `reid_system/pipeline.py` -- ties it all together; `run_pipeline()` is
  what `app.py`'s `/reid` route calls directly.

**Web UI**: Login -> **Re-ID** in the nav bar -> upload CCTV footage ->
pipeline runs (detection, tracking, embedding, matching, evaluation) ->
results page shows Recall@K, mAP, backend info, and every generated graph
(`track_trajectories.png`, `detections_per_frame.png`,
`similarity_matrix.png`, `recall_at_k.png`).

**CLI**: `python reid_system/pipeline.py [video_path]` (defaults to the
newest file in `uploads/videos/`, or `reid_system/data/campus_cctv_sample.mp4`
if nothing's been uploaded yet).

**Note on backends**: like the base detector, this auto-detects what's
actually installed. With just `requirements.txt`'s core deps
(`opencv-python-headless`, `scipy`, `filterpy`, `matplotlib`,
`scikit-learn`) it runs the classical-CV fallback end-to-end and produces
real graphs from real code. Installing `ultralytics`, `torch`,
`torchvision`, and `open-clip-torch` (same environment you already use
for the base app) switches it to real YOLO + DINOv2/CLIP automatically --
no code changes needed either way.
