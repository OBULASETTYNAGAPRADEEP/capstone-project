"""
pipeline.py
-----------
End-to-end run: campus CCTV video -> detection -> multi-object tracking
-> per-track crops -> embeddings -> gallery/query re-ID evaluation
(Recall@K, mAP) -> graphs.

Run with:
    python pipeline.py

Produces (all in outputs/):
    graphs/track_trajectories.png     -- tracked paths over the frame
    graphs/detections_per_frame.png   -- detector activity over time
    graphs/similarity_matrix.png      -- query-vs-gallery cosine sim heatmap
    graphs/recall_at_k.png            -- Recall@K bar chart (re-ID)
    metrics.json                      -- all numeric results, incl. backend used

This script auto-detects what's actually installed (see detection/detector.py
and embeddings/embedder.py): it will use real YOLO + DINOv2/CLIP if
`ultralytics`/`torch` are available, and transparently falls back to the
classical-CV implementations otherwise -- either way, every graph below
is generated from a real run against the real video, not mocked data.
"""

import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from detection.detector import get_detector
from tracking.tracker import SortTracker
from embeddings.embedder import get_embedder
from reid.matcher import recall_at_k, mean_average_precision_reid, cosine_similarity_matrix

VIDEO_PATH_DEFAULT = "uploads/videos"  # falls back to picking the newest upload if not given
OUT_DIR_DEFAULT = "reid_system/outputs"
FRAME_STRIDE = 4          # process every Nth frame (speed -- was 2)
MIN_CROPS_PER_TRACK = 4   # tracks need enough crops to form gallery+query
MAX_CROPS_PER_TRACK = 8   # cap crops embedded per track (4 gallery + 4 query) --
                           # bounds total embedding forward passes regardless of
                           # video length or how long a track stays on-screen


def run_detection_and_tracking(video_path):
    detector = get_detector(prefer="auto")
    tracker = SortTracker(iou_threshold=0.3, max_age=15, min_hits=4)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    frame_idx = 0
    det_counts = []
    track_history = {}     # track_id -> list of (frame_idx, bbox)
    crops_by_track = {}    # track_id -> list of (frame_idx, crop_bgr)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % FRAME_STRIDE == 0:
            detections = detector.detect(frame)
            det_counts.append((frame_idx, len(detections)))
            tracks = tracker.update(detections)
            for t in tracks:
                x1, y1, x2, y2 = [int(v) for v in t.bbox]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                if x2 - x1 < 10 or y2 - y1 < 10:
                    continue
                track_history.setdefault(t.id, []).append((frame_idx, (x1, y1, x2, y2)))
                crop = frame[y1:y2, x1:x2].copy()
                crops_by_track.setdefault(t.id, []).append((frame_idx, crop))
        frame_idx += 1

    cap.release()
    return {
        "detector_backend": detector.backend_name,
        "tracker_backend": tracker.backend_name,
        "frame_count": frame_idx,
        "det_counts": det_counts,
        "track_history": track_history,
        "crops_by_track": crops_by_track,
    }


def _evenly_sample(items, n):
    """Pick up to n evenly-spaced items from a list, preserving order."""
    if len(items) <= n:
        return items
    idxs = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in sorted(set(idxs))]


def build_reid_split(crops_by_track, embedder, min_crops=MIN_CROPS_PER_TRACK,
                      max_crops_per_track=MAX_CROPS_PER_TRACK):
    """
    Treat each track ID as an identity. Split each qualifying track's
    crops in half: first half -> gallery, second half -> query. This is
    the standard way to construct a re-ID gallery/query split when you
    don't have separate multi-camera ground truth -- different timestamps
    of the *same* tracked identity stand in for "seen again later".

    Crops are evenly subsampled to `max_crops_per_track` BEFORE embedding
    (bounds total forward passes regardless of video length), then ALL
    sampled crops across ALL tracks are embedded in one batched call via
    `embed_batch()` -- a single batched forward pass is far cheaper than
    one Python-level call per crop, especially for a real CPU-bound deep
    backend like DINOv2/CLIP.
    """
    gallery_ids, query_ids = [], []
    gallery_crops, query_crops = [], []

    for track_id, crops in crops_by_track.items():
        if len(crops) < min_crops:
            continue
        sampled = _evenly_sample(crops, max_crops_per_track)
        mid = len(sampled) // 2
        for _, crop in sampled[:mid]:
            gallery_crops.append(crop)
            gallery_ids.append(track_id)
        for _, crop in sampled[mid:]:
            query_crops.append(crop)
            query_ids.append(track_id)

    gallery_embs = embedder.embed_batch(gallery_crops) if gallery_crops else np.array([])
    query_embs = embedder.embed_batch(query_crops) if query_crops else np.array([])

    return (np.array(gallery_embs), gallery_ids,
            np.array(query_embs), query_ids)


def make_graphs(run_result, video_path, gallery_embs, gallery_ids, query_embs, query_ids,
                 recall_results, map_score, out_dir):
    os.makedirs(os.path.join(out_dir, "graphs"), exist_ok=True)
    plt.style.use("dark_background")
    accent = "#22d3c8"
    alert = "#ffb020"

    # --- 1. Track trajectories over the frame ---
    fig, ax = plt.subplots(figsize=(8, 5))
    cap = cv2.VideoCapture(video_path)
    ret, first_frame = cap.read()
    cap.release()
    if ret:
        ax.imshow(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB), alpha=0.35)
    cmap = plt.get_cmap("cool")
    ids = list(run_result["track_history"].keys())
    for i, tid in enumerate(ids):
        pts = run_result["track_history"][tid]
        xs = [((b[0] + b[2]) / 2) for _, b in pts]
        ys = [((b[1] + b[3]) / 2) for _, b in pts]
        ax.plot(xs, ys, marker="o", markersize=2, linewidth=1.5,
                 color=cmap(i / max(1, len(ids) - 1)), label=f"Track {tid}")
    ax.set_title(f"Multi-Object Track Trajectories\n({run_result['tracker_backend']})", fontsize=11)
    ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
    if len(ids) <= 12:
        ax.legend(fontsize=6, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "graphs", "track_trajectories.png"), dpi=150)
    plt.close(fig)

    # --- 2. Detections per processed frame ---
    fig, ax = plt.subplots(figsize=(8, 3.5))
    frames, counts = zip(*run_result["det_counts"]) if run_result["det_counts"] else ([], [])
    ax.plot(frames, counts, color=accent, linewidth=1.5)
    ax.fill_between(frames, counts, color=accent, alpha=0.15)
    ax.set_title(f"Detections per Frame ({run_result['detector_backend']})", fontsize=11)
    ax.set_xlabel("Frame #"); ax.set_ylabel("# Detections")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "graphs", "detections_per_frame.png"), dpi=150)
    plt.close(fig)

    # --- 3. Query-vs-gallery similarity matrix heatmap ---
    if len(gallery_embs) and len(query_embs):
        sim = cosine_similarity_matrix(query_embs, gallery_embs)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(sim, cmap="viridis", aspect="auto")
        ax.set_title("Query \u00d7 Gallery Cosine Similarity", fontsize=11)
        ax.set_xlabel("Gallery crop index"); ax.set_ylabel("Query crop index")
        fig.colorbar(im, ax=ax, label="cosine similarity")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "graphs", "similarity_matrix.png"), dpi=150)
        plt.close(fig)

    # --- 4. Recall@K bar chart ---
    if recall_results:
        fig, ax = plt.subplots(figsize=(6, 4))
        ks = list(recall_results.keys())
        vals = [recall_results[k] * 100 for k in ks]
        bars = ax.bar([f"@{k}" for k in ks], vals, color=accent)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
        ax.axhline(map_score * 100, color=alert, linestyle="--", linewidth=1,
                    label=f"mAP (re-ID) = {map_score*100:.1f}%")
        ax.set_ylim(0, 105)
        ax.set_ylabel("Recall (%)")
        ax.set_title("Re-Identification Recall@K", fontsize=11)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "graphs", "recall_at_k.png"), dpi=150)
        plt.close(fig)


def run_pipeline(video_path, out_dir=OUT_DIR_DEFAULT, progress_cb=None):
    """
    Importable entry point (used by Flask). Runs the full pipeline against
    `video_path` and writes graphs + metrics.json into `out_dir`.
    `progress_cb(stage: str)` is called at each stage if provided, so a
    caller (e.g. a Flask route) can surface progress to the user.
    Returns the metrics dict.
    """
    def _p(msg):
        print(msg)
        if progress_cb:
            progress_cb(msg)

    _p("[1/4] Running detection + tracking on " + video_path)
    run_result = run_detection_and_tracking(video_path)
    _p(f"      Detector backend : {run_result['detector_backend']}")
    _p(f"      Tracker backend  : {run_result['tracker_backend']}")
    _p(f"      Frames processed : {run_result['frame_count']}")
    _p(f"      Unique tracks    : {len(run_result['track_history'])}")

    _p("[2/4] Loading embedder + building gallery/query split")
    embedder = get_embedder(prefer="auto", backend="dinov2")
    _p(f"      Embedder backend : {embedder.backend_name}")
    gallery_embs, gallery_ids, query_embs, query_ids = build_reid_split(
        run_result["crops_by_track"], embedder
    )
    _p(f"      Gallery size     : {len(gallery_ids)}")
    _p(f"      Query size       : {len(query_ids)}")

    recall_results, map_score = {}, 0.0
    if len(gallery_ids) and len(query_ids):
        _p("[3/4] Computing Recall@K and mAP (re-ID)")
        recall_results = recall_at_k(query_embs, query_ids, gallery_embs, gallery_ids,
                                       k_values=(1, 3, 5))
        map_score = mean_average_precision_reid(query_embs, query_ids, gallery_embs, gallery_ids)
        for k, v in recall_results.items():
            _p(f"      Recall@{k}: {v*100:.1f}%")
        _p(f"      mAP (re-ID): {map_score*100:.1f}%")
    else:
        _p("[3/4] Not enough tracked crops for a gallery/query split -- skipping re-ID metrics.")

    _p("[4/4] Generating graphs -> " + out_dir + "/graphs/")
    make_graphs(run_result, video_path, gallery_embs, gallery_ids, query_embs, query_ids,
                recall_results, map_score, out_dir)

    metrics = {
        "video": os.path.basename(video_path),
        "detector_backend": run_result["detector_backend"],
        "tracker_backend": run_result["tracker_backend"],
        "embedder_backend": embedder.backend_name,
        "frames_processed": run_result["frame_count"],
        "unique_tracks": len(run_result["track_history"]),
        "gallery_size": len(gallery_ids),
        "query_size": len(query_ids),
        "recall_at_k": recall_results,
        "map_reid": map_score,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    _p("Done. Metrics written to " + out_dir + "/metrics.json")
    return metrics


def _pick_default_video():
    """CLI convenience: use data/campus_cctv_sample.mp4 if present, else the
    newest file under uploads/videos/ (as it exists in the combined app)."""
    here = os.path.dirname(__file__)
    sample = os.path.join(here, "data", "campus_cctv_sample.mp4")
    if os.path.exists(sample):
        return sample
    videos_dir = os.path.join(os.path.dirname(here), "uploads", "videos")
    if os.path.isdir(videos_dir):
        candidates = [os.path.join(videos_dir, f) for f in os.listdir(videos_dir)
                      if f.lower().endswith((".mp4", ".avi", ".mov"))]
        if candidates:
            return max(candidates, key=os.path.getmtime)
    raise FileNotFoundError("No video found -- pass one explicitly: python pipeline.py <video_path>")


def main():
    print("=" * 70)
    print("CAMPUS CCTV RE-IDENTIFICATION PIPELINE")
    print("=" * 70)
    video_path = sys.argv[1] if len(sys.argv) > 1 else _pick_default_video()
    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    run_pipeline(video_path, out_dir)
    print("=" * 70)


if __name__ == "__main__":
    main()
