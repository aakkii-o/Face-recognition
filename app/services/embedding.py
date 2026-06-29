"""
Service 2: 512-d ArcFace embedding
────────────────────────────────────
Uses InsightFace's buffalo_l recognition model (ArcFace backbone).

Input  : one face crop — BGR numpy array (any size, will be resized internally)
Output : 512-d float32 numpy array, L2-normalised
         (normalised so inner-product == cosine similarity → range [−1, 1])

Why L2-normalise?
  pgvector's <#> operator computes the *negative* inner product.
  On unit vectors: inner_product(a, b) = cos(θ).
  That means we can use <#> for cosine distance queries without a separate
  cosine-distance index type.
"""
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from loguru import logger

from app.core.config import get_settings

_settings = get_settings()


class EmbeddingService:
    def __init__(self) -> None:
        self._app: FaceAnalysis | None = None

    @property
    def model(self) -> FaceAnalysis:
        if self._app is None:
            logger.info("Loading ArcFace ...")
            self._app = FaceAnalysis(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
            )
            self._app.prepare(ctx_id=-1, det_size=(640, 640))
            logger.info("ArcFace ready.")
        return self._app

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray | None:
        if crop_bgr is None or crop_bgr.size == 0:
            return None

        # let InsightFace detect and embed the face itself
        faces = self.model.get(crop_bgr)
        if not faces:
            return None

        vec = faces[0].embedding.flatten().astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0.0:
            return None
        return vec / norm

    def embed_batch(self, crops: list[np.ndarray]) -> list[np.ndarray | None]:
        return [self.embed(c) for c in crops]


_svc: EmbeddingService | None = None

def get_embedding_service() -> EmbeddingService:
    global _svc
    if _svc is None:
        _svc = EmbeddingService()
    return _svc