"""
train.py
--------
Training script for the custom YOLO object detection model that recognizes:
    0 - laptop
    1 - cell phone
    2 - bottle

Usage:
    python train.py

Requirements:
    * A prepared dataset following the structure described in datasets/data.yaml
      (train/valid/test images + YOLO-format labels).
    * ultralytics package installed (pip install ultralytics).
    * A pretrained checkpoint (yolov11n.pt preferred, falls back to yolov8n.pt)
      will be downloaded automatically by the ultralytics library on first run
      if not already present in weights/.

Notes:
    - Because YOLOv11 / YOLOv8 checkpoints are already pretrained on the full
      COCO dataset (which already includes 'laptop', 'cell phone' and
      'bottle' as native classes), this script can be used in two modes:

        1. FINE-TUNE mode (recommended for a final-year project): fine-tune
           the pretrained model on your own curated 3-class dataset
           (e.g. downloaded from Roboflow Universe) to improve accuracy
           for your specific use-case / camera setup.

        2. ZERO-TRAINING mode: skip this script entirely and use the
           pretrained COCO weights directly with class-filtering
           (see detect.py -> TARGET_CLASSES). This is what app.py uses
           out-of-the-box so the system works immediately without a GPU
           or custom dataset.

    Run this script only if you have prepared your own dataset and want a
    specialized model saved to weights/best.pt.
"""

import os
import argparse
from ultralytics import YOLO


def get_base_weights():
    """
    Pick the best available pretrained checkpoint.
    Tries YOLOv11 nano first, falls back to YOLOv8 nano if v11 isn't
    available in the installed ultralytics version.
    """
    candidates = ["yolo11n.pt", "yolov8n.pt"]
    for ckpt in candidates:
        try:
            # Instantiating the model triggers an automatic download
            # (via ultralytics hub) if the weight file isn't present locally.
            model = YOLO(ckpt)
            print(f"[INFO] Using base checkpoint: {ckpt}")
            return model, ckpt
        except Exception as e:
            print(f"[WARN] Could not load {ckpt}: {e}")
    raise RuntimeError("No valid YOLO base checkpoint could be loaded.")


def train(data_yaml="datasets/data.yaml", epochs=50, img_size=640, batch_size=8,
          project_dir="runs/train", run_name="laptop_phone_bottle_yolo"):
    """
    Fine-tune a pretrained YOLO model on the custom 3-class dataset.
    """
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(
            f"data.yaml not found at '{data_yaml}'. "
            f"Please prepare your dataset first (see datasets/data.yaml)."
        )

    model, base_ckpt = get_base_weights()

    print("[INFO] Starting training...")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        project=project_dir,
        name=run_name,
        pretrained=True,
        patience=15,          # early stopping patience
        save=True,
        save_period=10,
        verbose=True,
        exist_ok=True
    )

    # Locate the best weights produced by training and copy to weights/best.pt
    best_weights_path = os.path.join(project_dir, run_name, "weights", "best.pt")
    if os.path.exists(best_weights_path):
        os.makedirs("weights", exist_ok=True)
        target = os.path.join("weights", "best.pt")
        import shutil
        shutil.copy(best_weights_path, target)
        print(f"[SUCCESS] Best model weights saved to: {target}")
    else:
        print("[WARN] Training finished but best.pt was not found at the expected path.")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLO model for laptop/phone/bottle detection")
    parser.add_argument("--data", type=str, default="datasets/data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    args = parser.parse_args()

    train(data_yaml=args.data, epochs=args.epochs, img_size=args.imgsz, batch_size=args.batch)
