"""
All face API routes in one file (easy to split later).

POST  /detect            – locate faces in a frame (no DB)
POST  /faces/enroll      – detect → embed → store in pgvector
POST  /faces/recognize   – detect → embed → cosine search in pgvector
GET   /faces             – list all enrolled identities
DELETE /faces/{id}       – remove by UUID
"""
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db
from app.core.utils import decode_upload
from app.core.config import get_settings
from app.models.schemas import DetectResponse, EnrollResponse, Match, RecognizeResponse
from app.services import detection as det_svc
from app.services import embedding as emb_svc
from app.services import vector_store as vs

router = APIRouter()
_settings = get_settings()


# ── 1. Detect (no DB) ─────────────────────────────────────────────────────────

@router.post("/detect", response_model=DetectResponse, tags=["Detection"])
async def detect(
    file: UploadFile = File(..., description="Camera frame — JPEG or PNG"),
):
    """
    Send a camera frame; get back bounding boxes and confidence scores.
    Nothing is stored. Use this to verify your camera feed is working.
    """
    frame = await decode_upload(file)
    detector = det_svc.get_detection_service()
    _, boxes, scores = detector.detect(frame)
    return DetectResponse(face_count=len(boxes), boxes=boxes, confidences=scores)


# ── 2. Enroll ─────────────────────────────────────────────────────────────────

@router.post("/faces/enroll", response_model=EnrollResponse, status_code=201, tags=["Faces"])
async def enroll(
    file: UploadFile = File(..., description="Image with exactly one face"),
    label: str = Form(..., description="Person name or ID"),
    db: AsyncSession = Depends(get_db),
):
    """
    Pipeline: frame → MTCNN detect → ArcFace embed → pgvector INSERT
    """
    frame = await decode_upload(file)
    detector = det_svc.get_detection_service()
    embedder = emb_svc.get_embedding_service()

    crops, _, _ = detector.detect(frame)
    if not crops:
         raise HTTPException(422, "No face detected in the image.")

    vec = embedder.embed(frame)

    if vec is None:
        raise HTTPException(422, "Could not generate embedding — try a clearer photo.")

    identity = await vs.enroll(db, label=label, embedding=vec)
    return EnrollResponse(id=identity.id, label=identity.label, created_at=identity.created_at)


# ── 3. Recognize ──────────────────────────────────────────────────────────────

@router.post("/faces/recognize", response_model=RecognizeResponse, tags=["Faces"])
async def recognize(
    file: UploadFile = File(..., description="Camera frame to identify"),
    db: AsyncSession = Depends(get_db),
):
    """
    Pipeline: frame → MTCNN detect → ArcFace embed → pgvector cosine search
    Returns the top-k candidates and whether the best match clears the threshold.
    """
    frame = await decode_upload(file)
    detector = det_svc.get_detection_service()
    embedder = emb_svc.get_embedding_service()

    crops, _, _ = detector.detect(frame)
    if not crops:
        raise HTTPException(422, "No face detected in the frame.")

    vec = embedder.embed(frame)
    if vec is None:
        raise HTTPException(422, "Could not generate embedding.")

    results = await vs.search(db, query_vec=vec)
    if not results:
        return RecognizeResponse(
            matched=False,
            threshold=_settings.recognition_threshold,
        )

    candidates = [
        Match(id=face.id, label=face.label, similarity=sim)
        for face, sim in results
    ]
    best = candidates[0]
    matched = best.similarity >= _settings.recognition_threshold

    return RecognizeResponse(
        matched=matched,
        threshold=_settings.recognition_threshold,
        best_match=best if matched else None,
        candidates=candidates,
    )


# ── 4. List / Delete ──────────────────────────────────────────────────────────

@router.get("/faces", tags=["Faces"])
async def list_faces(db: AsyncSession = Depends(get_db)):
    """Return all enrolled identities (id, label, created_at)."""
    from sqlalchemy import select
    from app.models.face_identity import FaceIdentity
    rows = (await db.execute(select(FaceIdentity))).scalars().all()
    return [{"id": str(r.id), "label": r.label, "created_at": r.created_at} for r in rows]


@router.delete("/faces/{face_id}", status_code=204, tags=["Faces"])
async def delete_face(face_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Remove one enrolled identity by UUID."""
    if not await vs.delete_by_id(db, face_id):
        raise HTTPException(404, "Identity not found.")
