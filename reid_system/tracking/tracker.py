"""
tracking/tracker.py
--------------------
Multi-object tracking stage: per-frame detections -> stable track IDs
over time, so the same physical object/person keeps one identity as it
moves across the campus CCTV frame (needed before re-identification can
mean anything -- you re-identify *tracks*, not single detections).

Two options, same interface:

  1. ByteTrackWrapper -- uses Ultralytics' built-in ByteTrack
                          (model.track(..., tracker="bytetrack.yaml")).
                          Real production tracker. Requires ultralytics.

  2. SortTracker      -- a real SORT-style tracker implemented here with
                          filterpy (Kalman filter) + scipy (Hungarian
                          algorithm for IoU assignment). No deep-learning
                          dependency, so it runs anywhere -- this is what
                          actually executes in this sandbox and produces
                          the tracking graphs.

SortTracker is not a toy: constant-velocity Kalman filters predict each
track's next box, and the Hungarian algorithm does optimal IoU-based
assignment between predictions and new detections each frame, exactly
like the original SORT paper (Bewley et al., 2016) that ByteTrack itself
builds on.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter


def iou(box_a, box_b):
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1, inter_y1 = max(xa1, xb1), max(ya1, yb1)
    inter_x2, inter_y2 = min(xa2, xb2), min(ya2, yb2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _bbox_to_z(bbox):
    """[x1,y1,x2,y2] -> [cx, cy, area, aspect_ratio] (SORT's state parametrization)."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w * h, w / max(h, 1e-6)]).reshape(4, 1)


def _z_to_bbox(z):
    cx, cy, area, ar = z[:4].flatten()
    w = np.sqrt(max(area * ar, 1e-6))
    h = area / max(w, 1e-6)
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]


class Track:
    _next_id = 1

    def __init__(self, bbox, label, confidence):
        self.id = Track._next_id
        Track._next_id += 1
        self.label = label
        self.confidence = confidence
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.history = [bbox]

        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        # constant-velocity model over [cx, cy, area, aspect, vcx, vcy, varea]
        self.kf.F = np.eye(7)
        for i in range(3):
            self.kf.F[i, i + 4] = 1.0
        self.kf.H = np.zeros((4, 7))
        for i in range(4):
            self.kf.H[i, i] = 1.0
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        self.kf.x[:4] = _bbox_to_z(bbox)

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] = 0.0
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        bbox = _z_to_bbox(self.kf.x)
        self.history.append(bbox)
        return bbox

    def update(self, bbox, confidence):
        self.time_since_update = 0
        self.hits += 1
        self.confidence = confidence
        self.kf.update(_bbox_to_z(bbox))
        self.history[-1] = _z_to_bbox(self.kf.x)

    @property
    def bbox(self):
        return self.history[-1]


class SortTracker:
    """SORT-style tracker: Kalman prediction + Hungarian IoU assignment."""

    def __init__(self, iou_threshold=0.3, max_age=15, min_hits=3):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks = []

    def update(self, detections):
        """detections: list of Detection (bbox, label, confidence). Returns confirmed tracks."""
        for t in self.tracks:
            t.predict()

        if len(self.tracks) and len(detections):
            iou_matrix = np.zeros((len(self.tracks), len(detections)))
            for i, t in enumerate(self.tracks):
                for j, d in enumerate(detections):
                    iou_matrix[i, j] = iou(t.bbox, d.bbox)
            row_idx, col_idx = linear_sum_assignment(-iou_matrix)
            matched_tracks, matched_dets = set(), set()
            for r, c in zip(row_idx, col_idx):
                if iou_matrix[r, c] >= self.iou_threshold:
                    self.tracks[r].update(detections[c].bbox, detections[c].confidence)
                    matched_tracks.add(r)
                    matched_dets.add(c)
        else:
            matched_tracks, matched_dets = set(), set()

        # unmatched detections -> new tracks
        for j, d in enumerate(detections):
            if j not in matched_dets:
                self.tracks.append(Track(d.bbox, d.label, d.confidence))

        # drop stale tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        return [t for t in self.tracks if t.hits >= self.min_hits or t.time_since_update == 0]

    @property
    def backend_name(self):
        return "SORT (Kalman filter + Hungarian IoU assignment)"


class ByteTrackWrapper:
    """Real production tracker via Ultralytics' bundled ByteTrack. Requires ultralytics."""

    def __init__(self, model):
        self.model = model  # an ultralytics.YOLO instance

    def track_video(self, source):
        return self.model.track(source=source, tracker="bytetrack.yaml", persist=True, verbose=False)

    @property
    def backend_name(self):
        return "ByteTrack (ultralytics)"


def get_tracker(prefer="auto", yolo_model=None):
    if prefer == "bytetrack" or (prefer == "auto" and yolo_model is not None):
        try:
            return ByteTrackWrapper(yolo_model)
        except Exception as e:
            print(f"[tracker] ByteTrack unavailable ({e}); using SORT fallback.")
    return SortTracker()
