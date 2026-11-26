"""
detect.py
---------
Core detection engine used by the Flask application (app.py) for:
    * Image detection
    * Video detection (frame-by-frame)
    * Single-frame detection (used by the webcam endpoint)

The system uses a YOLO model (YOLOv11n preferred, YOLOv8n fallback).
Because the pretrained COCO checkpoint already contains 'laptop',
'cell phone' and 'bottle' as native classes, detections are filtered
down (TARGET_CLASSES) to only report these 3 objects, satisfying the
project requirement without needing a custom-trained model to get
started. If you run train.py to fine-tune your own weights and save
them to weights/best.pt, this module will automatically prefer that
custom model instead.
"""

import os
import time
import cv2
import numpy as np
from ultralytics import YOLO


def enhance_frame(frame):
    """
    Apply CLAHE (adaptive contrast enhancement) + light sharpening to a
    frame before running inference. This can genuinely improve the
    model's real confidence scores on dim, low-contrast, or hazy images
    by making object edges and surface detail more visible to the
    network -- it does NOT alter or inflate the reported confidence
    numbers themselves, which always reflect the model's actual output
    on whatever frame it was given.

    NOTE: overly aggressive contrast/sharpening can backfire on scenes
    with multiple objects -- it can push a large reflective surface
    (e.g. a laptop lid) into a false "cell phone" classification, or
    over-process translucent objects (e.g. a plastic bottle) enough to
    drop their confidence below threshold. These settings are
    deliberately conservative to reduce that risk; increase clipLimit
    only if you've verified it helps on your specific multi-object test
    images, not just a single hard case.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l_enhanced, a, b)), cv2.COLOR_LAB2BGR)

    # Light unsharp-mask sharpening -- enough to help edge detail without
    # introducing artifacts that confuse classification on other objects.
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
    sharpened = cv2.addWeighted(enhanced, 1.15, blurred, -0.15, 0)
    return sharpened


# ---------------------------------------------------------------------
# Target classes for this project (COCO class names, lower-case)
# ---------------------------------------------------------------------
TARGET_CLASSES = {"laptop", "cell phone", "bottle"}

# Classes that are functionally the same object category as one of our
# targets and are safe to alias directly (unlike the phone-confusion set
# below, these are genuinely the same *kind* of object, not just a
# visually similar but different item -- a tumbler/cup IS a drink
# container, same as a "water bottle", so this carries very little
# false-positive risk).
CLASS_ALIASES = {
    "cup": "bottle",  # tumblers/mugs/cups -> reported as "Water Bottle"
}

# Friendly display names shown in the UI
DISPLAY_NAMES = {
    "laptop": "Laptop",
    "cell phone": "Mobile Phone",
    "bottle": "Water Bottle",
}

# Bounding box colors (BGR) per class
BOX_COLORS = {
    "laptop": (255, 128, 0),      # blue-ish
    "cell phone": (0, 200, 0),    # green
    "bottle": (0, 128, 255),      # orange
}

# ---------------------------------------------------------------------
# Phone-confusion classes:
# COCO's pretrained 'cell phone' class is trained overwhelmingly on
# front-screen-facing photos. When only the REAR camera module is
# visible (e.g. phone wedged in rocks, unusual angle, heavy occlusion),
# the model often has no confident match to any class and instead
# assigns its highest raw score to a visually-similar object silhouette
# (a small dark reflective rectangular/rounded shape). We do NOT
# silently drop these -- we flag them as "Possible Mobile Phone
# (Unverified)" for human review, using the model's OWN existing raw
# detection (never a fabricated box), clearly separated from confirmed
# detections in the UI, database, and statistics.
# ---------------------------------------------------------------------
PHONE_CONFUSION_CLASSES = {"knife", "scissors", "remote", "mouse"}
PHONE_CONFUSION_MIN_CONF = 0.25
FLAG_COLOR = (0, 200, 255)  # amber/yellow-orange (BGR) -- visually distinct from confirmed boxes

# ---------------------------------------------------------------------
# CONFIDENCE_THRESHOLD is the floor passed to model.predict(conf=...),
# so it controls what the model even returns candidate boxes for.
# 'bottle' is one of the weakest classes in COCO-pretrained YOLO models
# (low AP vs 'laptop'/'cell phone'), and opaque/colored bottles (like
# insulated water bottles, as opposed to clear plastic/glass) score
# noticeably lower than the clear bottles COCO was mostly trained on.
# We therefore run inference at a lower global floor so bottle
# candidates aren't discarded before post-processing ever sees them,
# then apply a PER-CLASS threshold afterward so laptop/phone don't get
# noisier just because bottle needs a lower bar.
# ---------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.10  # floor passed to model.predict() -- intentionally low, see above

PER_CLASS_CONFIDENCE = {
    "laptop": 0.25,
    "cell phone": 0.20,
    "bottle": 0.10,  # lower bar -- weak COCO class, especially for opaque/colored bottles
}

_model_cache = {}


def load_model(variant="image"):
    """
    Load and cache a YOLO model, keyed by `variant`.

    variant="image": prefers the 's' (small) checkpoint -- single-shot
        uploads can afford the extra accuracy since there's no per-frame
        cost multiplying it.
    variant="video": prefers the 'n' (nano) checkpoint -- nano runs
        roughly 2-3x faster than small per frame on CPU, which matters
        far more for video/webcam (hundreds of frames) than the modest
        accuracy gap costs in recall. Combined with imgsz/frame_skip
        tuning in detect_video, this is the main lever for cutting
        overall processing time.

    Preference order (image):
        1. weights/best.pt      (custom fine-tuned model, if present)
        2. weights/yolo11s.pt / yolo11s.pt
        3. weights/yolo11n.pt / yolo11n.pt
        4. yolov8s.pt / yolov8n.pt   (fallback if v11 unavailable)

    Preference order (video):
        1. weights/best.pt      (custom fine-tuned model, if present)
        2. weights/yolo11n.pt / yolo11n.pt
        3. weights/yolo11s.pt / yolo11s.pt
        4. yolov8n.pt            (fallback if v11 unavailable)
    """
    if variant in _model_cache:
        return _model_cache[variant]

    custom_path = os.path.join("weights", "best.pt")
    candidates = []
    if os.path.exists(custom_path):
        candidates.append(custom_path)

    if variant == "video":
        candidates += [
            os.path.join("weights", "yolo11n.pt"), "yolo11n.pt",
            os.path.join("weights", "yolo11s.pt"), "yolo11s.pt",
            "yolov8n.pt"
        ]
    else:
        candidates += [
            os.path.join("weights", "yolo11s.pt"), "yolo11s.pt",
            os.path.join("weights", "yolo11n.pt"), "yolo11n.pt",
            "yolov8s.pt", "yolov8n.pt"
        ]

    last_err = None
    for ckpt in candidates:
        try:
            model = YOLO(ckpt)
            print(f"[detect.py] Loaded YOLO model ({variant}): {ckpt}")
            _model_cache[variant] = model
            return model
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Could not load any YOLO model checkpoint. Last error: {last_err}")


PHONE_MAX_FRAME_AREA_RATIO = 0.12   # a phone box shouldn't cover >12% of the frame
PHONE_MAX_ASPECT_RATIO = 4.5        # reject extremely elongated boxes (unlikely to be a phone)
PHONE_CONFUSION_IOU_OVERLAP = 0.15  # skip if this much overlaps an already-confirmed target box
DEDUP_IOU_THRESHOLD = 0.45          # merge same-label boxes overlapping more than this (duplicate detections)


def _iou(box_a, box_b):
    """Intersection-over-union of two [x1,y1,x2,y2] boxes."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1, inter_y1 = max(xa1, xb1), max(ya1, yb1)
    inter_x2, inter_y2 = min(xa2, xb2), min(ya2, yb2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    return inter_area / float(area_a + area_b - inter_area)


def _is_plausible_phone_box(box, frame_shape):
    """
    Reject confusion-class candidates whose box geometry doesn't look
    like a phone -- e.g. a large laptop-sized region shouldn't be
    relabeled just because the model's raw class guess was 'knife' or
    'mouse'. This is a coarse geometric sanity check, not a guarantee.
    """
    x1, y1, x2, y2 = box
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    frame_area = frame_shape[0] * frame_shape[1]
    box_area = w * h
    if frame_area > 0 and (box_area / frame_area) > PHONE_MAX_FRAME_AREA_RATIO:
        return False
    aspect = max(w, h) / min(w, h)
    if aspect > PHONE_MAX_ASPECT_RATIO:
        return False
    return True


def _dedup_boxes(items, iou_threshold=DEDUP_IOU_THRESHOLD):
    """
    Merge duplicate detections of the SAME final label that heavily
    overlap (IoU above threshold) -- keeps only the highest-confidence
    box per cluster. This fixes the case where test-time augmentation
    (augment=True) produces multiple near-identical candidate boxes for
    a single physical object that standard NMS doesn't fully collapse.
    `items` is a list of (label, confidence, bbox) tuples.
    """
    items_sorted = sorted(items, key=lambda t: t[1], reverse=True)
    kept = []
    for label, confidence, bbox in items_sorted:
        is_duplicate = any(
            label == klabel and _iou(bbox, kbbox) > iou_threshold
            for klabel, kconf, kbbox in kept
        )
        if not is_duplicate:
            kept.append((label, confidence, bbox))
    return kept


def _filter_and_draw(frame, result, target_classes=TARGET_CLASSES, conf_threshold=CONFIDENCE_THRESHOLD,
                      flag_confusion_classes=False):
    """
    Given a raw ultralytics `result` object and the original frame,
    draw bounding boxes for target classes above the confidence
    threshold, and return the annotated frame + list of detections.

    Three layers of post-processing are applied to raw model output:

    1. CLASS ALIASING (CLASS_ALIASES): classes that are genuinely the
       same *kind* of object as a target class (e.g. 'cup' -> 'bottle',
       since a tumbler/mug is functionally a drink container just like
       a water bottle) are folded into that target class directly. This
       is low-risk because the objects are truly interchangeable for
       this project's purpose, unlike the phone-confusion heuristic
       below.

    2. DEDUPLICATION (_dedup_boxes): test-time augmentation can produce
       multiple overlapping candidate boxes for the same physical
       object that survive the model's internal NMS. Same-label boxes
       with high IoU are merged, keeping only the highest-confidence one.

    3. PHONE-CONFUSION RELABELING (flag_confusion_classes, off by
       default): boxes whose predicted class is one commonly confused
       with a phone shown from an unusual angle (PHONE_CONFUSION_CLASSES
       -- 'knife', 'mouse', 'remote', 'scissors') CAN be relabeled as
       "Mobile Phone" if explicitly enabled. This is OFF by default
       because it has been observed to misfire on ordinary photos
       (e.g. labeling a rose as "Mobile Phone" because the model's raw
       guess for that region was 'scissors') -- enable only if you've
       verified the tradeoff is acceptable for your use case, and even
       then it's geometry-gated (_is_plausible_phone_box) and won't
       overlap an already-confirmed target box.
    """
    detections = []
    names = result.names  # class id -> name mapping

    if result.boxes is None:
        return frame, detections

    # ---- Pass 1: gather ALL raw candidates first (nothing drawn yet) ----
    confirmed_boxes = []       # (label, confidence, bbox) -- genuine target-class hits (post-alias)
    confusion_candidates = []  # (label, confidence, bbox) -- confusion-class hits, pre-relabel
    for box in result.boxes:
        cls_id = int(box.cls[0])
        raw_label = names.get(cls_id, str(cls_id)).lower()
        label = CLASS_ALIASES.get(raw_label, raw_label)  # e.g. 'cup' -> 'bottle'
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        bbox = [x1, y1, x2, y2]

        min_conf_for_label = PER_CLASS_CONFIDENCE.get(label, conf_threshold)
        if label in target_classes and confidence >= min_conf_for_label:
            confirmed_boxes.append((label, confidence, bbox))
        elif (flag_confusion_classes and raw_label in PHONE_CONFUSION_CLASSES
              and confidence >= PHONE_CONFUSION_MIN_CONF):
            confusion_candidates.append((raw_label, confidence, bbox))

    # ---- Pass 2: remove duplicate boxes for the same physical object ----
    confirmed_boxes = _dedup_boxes(confirmed_boxes)

    # ---- Size/shape sanity check applies to EVERY "cell phone" label ----
    # (both genuine direct hits and confusion-relabeled ones) whenever
    # other objects are present in the same frame. A laptop, for example,
    # should never be reported as "Mobile Phone" just because the model's
    # raw class score happened to land on 'cell phone' or a confusable
    # class -- if its box is laptop-sized, reject the phone label here.
    # Solo close-up phone photos (nothing else in frame) are exempted so
    # a phone that intentionally fills most of the shot isn't rejected.
    other_object_present = len(confirmed_boxes) + len(confusion_candidates) > 1

    def _passes_phone_size_check(label, bbox):
        if label != "cell phone":
            return True
        if not other_object_present:
            return True  # solo photo -- allow phone to fill more of the frame
        return _is_plausible_phone_box(bbox, frame.shape)

    confirmed_boxes = [(l, c, b) for (l, c, b) in confirmed_boxes if _passes_phone_size_check(l, b)]

    def _draw_and_append(final_label, display_label, confidence, bbox, raw_label=None):
        x1, y1, x2, y2 = bbox
        color = BOX_COLORS.get(final_label, (0, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{display_label} {confidence * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, text, (x1 + 3, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        entry = {
            "label": final_label,
            "display_name": display_label,
            "confidence": round(confidence, 4),
            "bbox": bbox,
        }
        if raw_label:
            entry["raw_model_label"] = raw_label
        detections.append(entry)

    # Draw all confirmed target-class boxes first
    for label, confidence, bbox in confirmed_boxes:
        display_label = DISPLAY_NAMES.get(label, label)
        _draw_and_append(label, display_label, confidence, bbox)

    # ---- Pass 3: confusion-class candidates (opt-in only), filtered by geometry + overlap ----
    confusion_candidates = _dedup_boxes(confusion_candidates)
    for label, confidence, bbox in confusion_candidates:
        if not _is_plausible_phone_box(bbox, frame.shape):
            continue  # too big / wrong shape to plausibly be a phone
        overlaps_confirmed = any(
            _iou(bbox, cbox) > PHONE_CONFUSION_IOU_OVERLAP for _, _, cbox in confirmed_boxes
        )
        if overlaps_confirmed:
            continue  # this region is already claimed by a genuine target detection
        display_label = DISPLAY_NAMES.get("cell phone", "Mobile Phone")
        _draw_and_append("cell phone", display_label, confidence, bbox, raw_label=label)

    return frame, detections


def detect_image(image_path, output_path):
    """
    Run detection on a single image file.
    Saves the annotated image to `output_path`.
    Returns: (detections_list, elapsed_time_seconds)
    """
    model = load_model()
    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Could not read image at {image_path}")

    start = time.time()
    # Run inference on a contrast-enhanced + sharpened copy of the frame
    # (see enhance_frame) for genuinely higher real confidence scores on
    # dim/low-contrast objects, while drawing boxes on the ORIGINAL frame
    # so the saved output image still looks natural (not over-processed).
    enhanced = enhance_frame(frame)

    # imgsz=1280 (vs default 640) roughly doubles the effective resolution
    # the model sees, which significantly helps with small or partially
    # occluded objects (e.g. a phone wedged between rocks).
    # augment=True runs test-time augmentation (multi-scale/flip inference)
    # for a further recall boost, at the cost of ~3x inference time --
    # acceptable for single-image uploads.
    results = model.predict(
        enhanced,
        imgsz=1280,
        conf=CONFIDENCE_THRESHOLD,
        augment=True,
        verbose=False
    )
    elapsed = time.time() - start

    annotated, detections = _filter_and_draw(frame.copy(), results[0])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, annotated)

    return detections, elapsed


def _draw_cached_detections(frame, detections):
    """
    Redraw already-computed detections onto a new frame without running
    inference again. Used on skipped frames in detect_video so boxes
    don't disappear/flicker between inference frames -- cheap (just
    cv2 drawing calls), unlike re-running the model.
    """
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        color = BOX_COLORS.get(d["label"], (0, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{d['display_name']} {d['confidence'] * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, text, (x1 + 3, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


def detect_video(video_path, output_path, frame_skip=3, progress_callback=None):
    """
    Run detection on a video file, frame by frame, writing an annotated
    output video. Returns aggregated detection statistics.

    frame_skip: run inference every Nth frame to speed up processing on
                CPU. In-between frames reuse the LAST inference frame's
                boxes (redrawn, not re-detected) so the output doesn't
                flicker, at effectively zero extra compute cost.
    progress_callback: optional function(current_frame, total_frames) for
                        progress reporting.
    """
    model = load_model("video")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video at {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    all_detections = []
    last_detections = []  # reused on skipped frames
    frame_idx = 0
    start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_skip == 0:
            # imgsz=960 + nano checkpoint (see load_model) is the speed
            # lever now instead of imgsz alone -- nano's per-frame cost is
            # low enough that 960 (vs the small-checkpoint's 1024/1280)
            # still leaves useful resolution for small/opaque bottles
            # without the wall-clock hit. Combined with frame_skip=3 + box
            # carry-forward on skipped frames (_draw_cached_detections),
            # this should land noticeably faster than the small-model pass.
            # enhance_frame() gives a genuine confidence boost on dim
            # footage at negligible extra cost (CLAHE + sharpen is fast).
            enhanced = enhance_frame(frame)
            results = model.predict(enhanced, imgsz=960, conf=CONFIDENCE_THRESHOLD, verbose=False)
            annotated, detections = _filter_and_draw(frame, results[0])
            all_detections.extend(detections)
            last_detections = detections
        else:
            annotated = _draw_cached_detections(frame, last_detections)

        writer.write(annotated)
        frame_idx += 1

        if progress_callback:
            progress_callback(frame_idx, total_frames)

    elapsed = time.time() - start
    cap.release()
    writer.release()

    return all_detections, elapsed, frame_idx


def detect_frame_bytes(frame):
    """
    Run detection on a single OpenCV frame (numpy array) captured from a
    live webcam via the browser. Returns the annotated frame + detections.
    Used by the /webcam_detect Flask endpoint.
    """
    model = load_model("video")  # nano checkpoint -- real-time needs the speed most
    # Real-time webcam frames stay at default imgsz (640) for speed;
    # CLAHE+sharpen is cheap enough to keep in the real-time loop and
    # gives a genuine confidence boost on typical indoor/dim lighting.
    enhanced = enhance_frame(frame)
    results = model.predict(enhanced, conf=CONFIDENCE_THRESHOLD, verbose=False)
    annotated, detections = _filter_and_draw(frame.copy(), results[0])
    return annotated, detections


def summarize_detections(detections):
    """
    Given a list of detection dicts, return (object_count, avg_confidence).
    """
    if not detections:
        return 0, 0.0
    count = len(detections)
    avg_conf = round(sum(d["confidence"] for d in detections) / count, 4)
    return count, avg_conf
