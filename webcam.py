"""
webcam.py
---------
Standalone script to run live webcam detection directly in an OpenCV
window (outside of the Flask web app). Useful for quick local testing
of the trained model without going through the browser.

Usage:
    python webcam.py

Controls:
    q - quit
    s - save current annotated frame to outputs/images/
"""

import cv2
import os
import time
from datetime import datetime
from detect import detect_frame_bytes, summarize_detections


def run_webcam(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[ERROR] Could not access webcam. Check camera index / permissions.")
        return

    print("[INFO] Starting webcam detection. Press 'q' to quit, 's' to save a frame.")
    os.makedirs("outputs/images", exist_ok=True)

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from webcam.")
            break

        annotated, detections = detect_frame_bytes(frame)
        count, avg_conf = summarize_detections(detections)

        # FPS overlay
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time

        cv2.putText(annotated, f"FPS: {fps:.1f} | Objects: {count} | Avg Conf: {avg_conf*100:.1f}%",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("AI Object Detection - Live Webcam (press q to quit)", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            fname = f"outputs/images/webcam_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(fname, annotated)
            print(f"[INFO] Frame saved to {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()
