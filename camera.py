"""
camera.py — Real-time face detection from your webcam
──────────────────────────────────────────────────────
Reads frames from your camera, sends them to the running FastAPI server,
and draws bounding boxes + labels on screen.

Usage
-----
  # Detect only (no recognition):
  python camera.py

  # Enroll yourself first (press E while running, type a label):
  python camera.py --mode enroll --label "Alice"

  # Recognize against enrolled faces:
  python camera.py --mode recognize

Keys while running
  Q  — quit
  E  — enroll the current frame (only in enroll mode)
  S  — save the current frame as a JPEG
"""
import argparse
import io
import sys
import time

import cv2
import httpx
import numpy as np

API_BASE = "http://localhost:8000/api/v1"
FRAME_INTERVAL = 0.15          # seconds between API calls (≈ 6 fps to the server)
BOX_COLOR_DEFAULT = (0, 220, 0)
BOX_COLOR_MATCHED = (255, 180, 0)
BOX_COLOR_UNKNOWN = (0, 80, 220)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def encode_frame(frame: np.ndarray) -> bytes:
    """Encode a BGR frame as JPEG bytes."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame")
    return buf.tobytes()


def call_detect(client: httpx.Client, frame: np.ndarray) -> dict:
    resp = client.post(
        f"{API_BASE}/detect",
        files={"file": ("frame.jpg", encode_frame(frame), "image/jpeg")},
        timeout=5.0,
    )
    resp.raise_for_status()
    return resp.json()


def call_recognize(client: httpx.Client, frame: np.ndarray) -> dict:
    resp = client.post(
        f"{API_BASE}/faces/recognize",
        files={"file": ("frame.jpg", encode_frame(frame), "image/jpeg")},
        timeout=5.0,
    )
    if resp.status_code == 422:
        return {"matched": False, "candidates": [], "threshold": 0.35}
    resp.raise_for_status()
    return resp.json()


def call_enroll(client: httpx.Client, frame: np.ndarray, label: str) -> dict:
    resp = client.post(
        f"{API_BASE}/faces/enroll",
        files={"file": ("frame.jpg", encode_frame(frame), "image/jpeg")},
        data={"label": label},
        timeout=10.0,
    )
    resp.raise_for_status()
    return resp.json()


def draw_detect(frame: np.ndarray, result: dict) -> np.ndarray:
    out = frame.copy()
    for box, conf in zip(result.get("boxes", []), result.get("confidences", [])):
        x1, y1, x2, y2 = box
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR_DEFAULT, 2)
        cv2.putText(out, f"{conf:.2f}", (x1, y1 - 6), FONT, 0.5, BOX_COLOR_DEFAULT, 1)
    count = result.get("face_count", 0)
    cv2.putText(out, f"Faces: {count}", (10, 28), FONT, 0.8, (255, 255, 255), 2)
    return out


def draw_recognize(frame: np.ndarray, result: dict) -> np.ndarray:
    out = frame.copy()
    matched = result.get("matched", False)
    best = result.get("best_match")

    color = BOX_COLOR_MATCHED if matched else BOX_COLOR_UNKNOWN
    label = best["label"] if (matched and best) else "Unknown"
    sim   = f" ({best['similarity']:.2f})" if (matched and best) else ""

    # We don't have per-face boxes from the recognize endpoint,
    # so draw a status banner at the top.
    banner = f"{label}{sim}"
    cv2.rectangle(out, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(out, banner, (10, 28), FONT, 0.9, color, 2)
    return out


def run(mode: str, label: str, camera_idx: int) -> None:
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {camera_idx}", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Camera opened. Mode: {mode}. Press Q to quit.")
    last_call = 0.0
    last_result: dict = {}
    enroll_pending = False

    with httpx.Client() as client:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERROR] Failed to read frame.", file=sys.stderr)
                break

            now = time.monotonic()

            # ── Periodic API call ─────────────────────────────────────────
            if now - last_call >= FRAME_INTERVAL:
                last_call = now
                try:
                    if enroll_pending and mode == "enroll":
                        result = call_enroll(client, frame, label)
                        print(f"[ENROLLED] id={result['id']}  label={result['label']}")
                        enroll_pending = False
                        last_result = {"enrolled": True, "label": result["label"]}
                    elif mode == "recognize":
                        last_result = call_recognize(client, frame)
                    else:
                        last_result = call_detect(client, frame)
                except httpx.RequestError as exc:
                    print(f"[WARN] API unreachable: {exc}")
                except Exception as exc:
                    print(f"[WARN] {exc}")

            # ── Draw overlay ──────────────────────────────────────────────
            if mode == "recognize":
                display = draw_recognize(frame, last_result)
            else:
                display = draw_detect(frame, last_result)

            # Mode badge
            cv2.putText(
                display, f"[{mode.upper()}]",
                (display.shape[1] - 130, 28), FONT, 0.7, (200, 200, 200), 1
            )

            cv2.imshow("Face Detection", display)

            # ── Key handling ──────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("e") and mode == "enroll":
                enroll_pending = True
                print(f"[INFO] Enroll triggered for label={label!r}")
            elif key == ord("s"):
                fname = f"frame_{int(time.time())}.jpg"
                cv2.imwrite(fname, frame)
                print(f"[INFO] Saved {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time face detection camera client")
    parser.add_argument("--mode", choices=["detect", "enroll", "recognize"], default="detect")
    parser.add_argument("--label", default="person", help="Label for enroll mode")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    args = parser.parse_args()
    run(mode=args.mode, label=args.label, camera_idx=args.camera)
