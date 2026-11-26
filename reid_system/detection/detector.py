"""
detection/detector.py
----------------------
Object detection stage of the pipeline: campus CCTV frame -> bounding boxes.

Two implementations are provided behind one interface (`Detector`):

  1. YOLODetector   -- the real detector. Wraps Ultralytics YOLO (v8/v11).
                        This is what should run in production / on a
                        machine with `pip install ultralytics` + a GPU or
                        decent CPU. It reuses the same weights/yolo11s.pt
                        convention as the original object_detection_system.

  2. ClassicalDetector -- a dependency-light fallback used automatically
                        when `ultralytics`/`torch` are not importable
                        (e.g. this sandbox: no internet access to the
                        model-weight hosts, no disk space for torch).
                        It uses OpenCV's built-in HOG person detector plus
                        a motion/contour-based proposal generator, so it
                        can still produce real bounding boxes on real
                        video frames -- just with classical CV instead of
                        a deep network.

`get_detector()` picks whichever is available so the rest of the
pipeline (tracking, embeddings, evaluation) never has to know which one
is running.
"""

import cv2
import numpy as np

TARGET_CLASSES = {"laptop", "cell phone", "bottle", "person", "backpack"}


def _box_iou(box_a, box_b):
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class Detection:
    __slots__ = ("bbox", "label", "confidence")

    def __init__(self, bbox, label, confidence):
        self.bbox = bbox            # (x1, y1, x2, y2) in pixel coords
        self.label = label
        self.confidence = confidence

    def __repr__(self):
        return f"Detection({self.label}, {self.confidence:.2f}, {self.bbox})"


class YOLODetector:
    """Real detector. Requires `pip install ultralytics`."""

    def __init__(self, weights_path="weights/yolo11s.pt", conf=0.20):
        from ultralytics import YOLO  # deferred import -- optional dependency
        self.model = YOLO(weights_path)
        self.conf = conf

    def detect(self, frame):
        results = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        out = []
        for box in results.boxes:
            label = results.names[int(box.cls[0])]
            if label not in TARGET_CLASSES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            out.append(Detection((x1, y1, x2, y2), label, float(box.conf[0])))
        return out

    @property
    def backend_name(self):
        return "YOLOv11 (ultralytics)"


class ClassicalDetector:
    """
    Dependency-light fallback: HOG person detector + background-subtraction
    motion proposals for generic "object" boxes. No pretrained deep
    weights required, so it runs anywhere OpenCV runs.

    Not a substitute for YOLO's class accuracy -- it exists so the rest
    of the pipeline (tracking / re-id / evaluation) has real detections
    to work with in environments where YOLO can't be installed.
    """

    def __init__(self, min_area=4000):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=60, detectShadows=False
        )
        self.min_area = min_area
        self._warmed_up_frames = 0

    def detect(self, frame):
        out = []

        # --- People, via HOG+SVM (classical, no internet required) ---
        rects, weights = self.hog.detectMultiScale(
            frame, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        for (x, y, w, h), score in zip(rects, weights):
            out.append(Detection((x, y, x + w, y + h), "person", float(min(score / 2.0, 0.99))))

        # --- Generic foreground objects, via motion/background subtraction ---
        fg = self.bg_sub.apply(frame)
        self._warmed_up_frames += 1
        if self._warmed_up_frames > 30:  # let MOG2 build a stable background model first
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            fg = cv2.dilate(fg, np.ones((5, 5), np.uint8), iterations=1)
            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = []
            for c in contours:
                area = cv2.contourArea(c)
                if area < self.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                conf = float(min(0.4 + area / 60000.0, 0.95))
                boxes.append(((x, y, x + w, y + h), conf))
            # simple NMS so overlapping motion blobs don't spawn duplicate tracks
            boxes.sort(key=lambda b: -b[1])
            kept = []
            for bbox, conf in boxes:
                if all(_box_iou(bbox, kb[0]) < 0.35 for kb in kept):
                    kept.append((bbox, conf))
            for bbox, conf in kept:
                out.append(Detection(bbox, "object", conf))
        return out

    @property
    def backend_name(self):
        return "Classical CV fallback (HOG person detector + MOG2 motion proposals)"


def get_detector(weights_path="weights/yolo11s.pt", conf=0.20, prefer="auto"):
    """
    Returns a ready-to-use detector. `prefer`:
      "auto"       -- try YOLO, fall back to classical automatically.
      "yolo"       -- force YOLO (raises if ultralytics isn't installed).
      "classical"  -- force the classical fallback.
    """
    if prefer == "classical":
        return ClassicalDetector()
    if prefer == "yolo":
        return YOLODetector(weights_path, conf)
    try:
        return YOLODetector(weights_path, conf)
    except Exception as e:
        print(f"[detector] ultralytics/YOLO unavailable ({e}); using classical fallback.")
        return ClassicalDetector()
