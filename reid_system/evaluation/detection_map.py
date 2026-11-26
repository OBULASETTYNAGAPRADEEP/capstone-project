"""
evaluation/detection_map.py
-----------------------------
Mean Average Precision (mAP) for the detection stage -- the standard
object-detection metric (as used in COCO/Pascal VOC benchmarks).

For a single class:
  1. Sort predicted boxes by confidence, descending.
  2. Walk down the list; each prediction is a TP if its IoU with an
     unmatched ground-truth box of the same class exceeds `iou_thresh`,
     otherwise FP.
  3. Accumulate precision/recall at each step -> precision-recall curve.
  4. AP = area under the (interpolated) precision-recall curve.

mAP = mean of AP over all classes.

This module is fully general -- it doesn't care whether the boxes came
from YOLO or the classical fallback detector, so it's ready to score
real YOLO predictions once ultralytics/GPU are available, and is what
actually runs against the classical detector's output in this sandbox.
"""

import numpy as np


def _iou(box_a, box_b):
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


def average_precision_for_class(preds, gts, iou_thresh=0.5):
    """
    preds: list of (frame_id, bbox, confidence) for one class, any order.
    gts:   list of (frame_id, bbox) for one class (ground truth).
    Returns (ap, precision_curve, recall_curve).
    """
    preds = sorted(preds, key=lambda p: -p[2])
    n_gt = len(gts)
    if n_gt == 0:
        return 0.0, np.array([]), np.array([])

    gt_by_frame = {}
    for frame_id, bbox in gts:
        gt_by_frame.setdefault(frame_id, []).append({"bbox": bbox, "matched": False})

    tp = np.zeros(len(preds))
    fp = np.zeros(len(preds))
    for i, (frame_id, bbox, _conf) in enumerate(preds):
        candidates = gt_by_frame.get(frame_id, [])
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(candidates):
            if g["matched"]:
                continue
            iou_val = _iou(bbox, g["bbox"])
            if iou_val > best_iou:
                best_iou, best_j = iou_val, j
        if best_iou >= iou_thresh:
            candidates[best_j]["matched"] = True
            tp[i] = 1
        else:
            fp[i] = 1

    tp_cum, fp_cum = np.cumsum(tp), np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    # 11-point interpolation (Pascal VOC style) for a smooth, standard AP
    recall_levels = np.linspace(0, 1, 11)
    interp_precisions = []
    for r in recall_levels:
        mask = recall >= r
        interp_precisions.append(precision[mask].max() if mask.any() else 0.0)
    ap = float(np.mean(interp_precisions))
    return ap, precision, recall


def mean_average_precision(preds_by_class, gts_by_class, iou_thresh=0.5):
    """
    preds_by_class / gts_by_class: {class_name: [...]} as described above.
    Returns (mAP, {class_name: AP}).
    """
    per_class_ap = {}
    for cls, gts in gts_by_class.items():
        preds = preds_by_class.get(cls, [])
        ap, _, _ = average_precision_for_class(preds, gts, iou_thresh)
        per_class_ap[cls] = ap
    mAP = float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0
    return mAP, per_class_ap
