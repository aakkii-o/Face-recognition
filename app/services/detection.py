"""
Service 1: Real-time face detection
────────────────────────────────────
Uses FaceNet's MTCNN to find faces in a frame from your camera.

Input  : BGR numpy array (a single video frame or uploaded image)
Output : - aligned face crops  (list of np.ndarray, BGR, uint8)
         - bounding boxes      (list of [x1, y1, x2, y2])
         - detection scores    (list of float)
"""
import numpy as np
from facenet_pytorch import MTCNN
from loguru import logger
from PIL import Image


# MTCNN thresholds: P-Net / R-Net / O-Net
_THRESHOLDS = [0.6, 0.7, 0.7]
_MIN_FACE_PX = 20


class DetectionService:
    def __init__(self) -> None:
        self._mtcnn: MTCNN | None = None

    # lazy-load so the model isn't imported at process start
    @property
    def mtcnn(self) -> MTCNN:
        if self._mtcnn is None:
            logger.info("Loading MTCNN …")
            self._mtcnn = MTCNN(
                min_face_size=_MIN_FACE_PX,
                thresholds=_THRESHOLDS,
                keep_all=True,      # return every face in the frame
                post_process=False, # raw pixel tensor (0-255)
            )
            logger.info("MTCNN ready.")
        return self._mtcnn

    def detect(
        self, frame_bgr: np.ndarray
    ) -> tuple[list[np.ndarray], list[list[int]], list[float]]:
        """
        Detect all faces in one camera frame.

        Returns
        -------
        crops  : aligned face crops, BGR uint8
        boxes  : [[x1,y1,x2,y2], ...]
        scores : confidence per face
        """
        # MTCNN expects RGB PIL image
        rgb = Image.fromarray(frame_bgr[..., ::-1])
        raw_boxes, raw_scores = self.mtcnn.detect(rgb)

        if raw_boxes is None:
            return [], [], []

        crops, boxes, scores = [], [], []
        for box, score in zip(raw_boxes, raw_scores):
            if score is None or score < _THRESHOLDS[-1]:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            # clamp to image boundary
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame_bgr.shape[1], x2), min(frame_bgr.shape[0], y2)
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(crop)
            boxes.append([x1, y1, x2, y2])
            scores.append(float(score))

        return crops, boxes, scores


# ── Module-level singleton ────────────────────────────────────────────────────
_svc: DetectionService | None = None

def get_detection_service() -> DetectionService:
    global _svc
    if _svc is None:
        _svc = DetectionService()
    return _svc
