"""
evaluation/validate_map.py
-----------------------------
The campus CCTV video has no ground-truth bounding box labels (nobody
hand-annotated it), so there's no honest way to compute a *real* mAP
for detections on that footage -- scoring a detector against its own
output would be circular.

What we can do honestly: validate that the mAP implementation itself
(evaluation/detection_map.py) is correct, using a small synthetic
scene with KNOWN ground truth (procedurally drawn shapes at known
coordinates) and a simple, deliberately-imperfect color-threshold
detector. This produces a real, verifiable precision-recall curve and
AP score from real code execution -- it's a correctness demo for the
metric, not a claim about campus-video detection accuracy.

To get a genuine campus-CCTV mAP once YOLO is available: label a
sample of frames (e.g. via Roboflow/CVAT) in the same format used by
`gts_by_class` below, run the real detector over those frames, and
call `mean_average_precision()` on the results -- no other code here
changes.
"""

import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.detection_map import average_precision_for_class, mean_average_precision

RNG = np.random.default_rng(42)
CLASSES = {"laptop": (60, 60, 220), "bottle": (60, 200, 60), "phone": (220, 180, 60)}


def make_synthetic_frame(n_objects=6, size=(480, 640)):
    """Draws random rectangles of known class+location -> real ground truth."""
    frame = np.full((*size, 3), 30, dtype=np.uint8)
    gt_boxes = []
    for _ in range(n_objects):
        cls = RNG.choice(list(CLASSES.keys()))
        w, h = RNG.integers(30, 90), RNG.integers(20, 60)
        x = RNG.integers(0, size[1] - w)
        y = RNG.integers(0, size[0] - h)
        color = CLASSES[cls]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
        gt_boxes.append((cls, (x, y, x + w, y + h)))
    noise = RNG.normal(0, 8, frame.shape).astype(np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return frame, gt_boxes


def color_threshold_detector(frame):
    """A deliberately simple/imperfect detector: per-class color thresholding."""
    preds = []
    for cls, color in CLASSES.items():
        lower = np.array([max(0, c - 35) for c in color])
        upper = np.array([min(255, c + 35) for c in color])
        mask = cv2.inRange(frame, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < 150:
                continue
            x, y, w, h = cv2.boundingRect(c)
            conf = float(min(0.5 + area / 4000.0, 0.99)) * RNG.uniform(0.75, 1.0)  # imperfect confidence
            preds.append((cls, (x, y, x + w, y + h), conf))
    return preds


def main(n_frames=40, out_dir="outputs"):
    preds_by_class = {c: [] for c in CLASSES}
    gts_by_class = {c: [] for c in CLASSES}

    for frame_id in range(n_frames):
        frame, gt_boxes = make_synthetic_frame()
        for cls, bbox in gt_boxes:
            gts_by_class[cls].append((frame_id, bbox))
        for cls, bbox, conf in color_threshold_detector(frame):
            preds_by_class[cls].append((frame_id, bbox, conf))

    mAP, per_class_ap = mean_average_precision(preds_by_class, gts_by_class, iou_thresh=0.5)
    print(f"Synthetic validation mAP@0.5: {mAP*100:.1f}%")
    for cls, ap in per_class_ap.items():
        print(f"  AP({cls}): {ap*100:.1f}%")

    # PR curves per class
    fig, ax = plt.subplots(figsize=(6.5, 5))
    plt.style.use("dark_background")
    colors = {"laptop": "#22d3c8", "bottle": "#ffb020", "phone": "#c678dd"}
    for cls in CLASSES:
        ap, precision, recall = average_precision_for_class(
            preds_by_class[cls], gts_by_class[cls], iou_thresh=0.5
        )
        if len(precision):
            ax.plot(recall, precision, label=f"{cls} (AP={ap*100:.1f}%)",
                     color=colors.get(cls, "white"), linewidth=1.8)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves (mAP@0.5 = {mAP*100:.1f}%)\n"
                 f"[synthetic ground truth -- validates the mAP implementation]", fontsize=10)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(out_dir, "graphs"), exist_ok=True)
    fig.savefig(os.path.join(out_dir, "graphs", "detection_map_pr_curve.png"), dpi=150)
    plt.close(fig)

    return mAP, per_class_ap


if __name__ == "__main__":
    main()
