import uuid
from datetime import datetime
from pydantic import BaseModel, Field


class EnrollResponse(BaseModel):
    id: uuid.UUID
    label: str
    created_at: datetime
    model_config = {"from_attributes": True}


class Match(BaseModel):
    id: uuid.UUID
    label: str
    similarity: float = Field(..., ge=0.0, le=1.0)


class RecognizeResponse(BaseModel):
    matched: bool
    threshold: float
    best_match: Match | None = None
    candidates: list[Match] = []


class DetectResponse(BaseModel):
    face_count: int
    boxes: list[list[int]]        # [[x1,y1,x2,y2], ...]
    confidences: list[float]
