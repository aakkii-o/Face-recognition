"""
Service 3: pgvector store
──────────────────────────
Stores 512-d ArcFace embeddings in PostgreSQL and queries them with
cosine similarity via pgvector's HNSW index.

Schema bootstrapped automatically on first startup — no Alembic needed.

Cosine similarity with pgvector
────────────────────────────────
pgvector's <#> operator = *negative* inner product.
Because our embeddings are L2-normalised (from embedding.py):
    inner_product(a, b)  ==  cosine_similarity(a, b)   ∈ [−1, 1]
We negate to get ascending distance order, then map back to [0, 1]:
    similarity_score = 1 − distance   where distance = 1 − cosine_sim
                     = (1 + inner_product) / 2          (for unit vectors)
"""
import uuid

import numpy as np
from loguru import logger
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.models.face_identity import FaceIdentity

_settings = get_settings()


# ── Schema bootstrap ──────────────────────────────────────────────────────────

async def bootstrap(session: AsyncSession) -> None:
    """
    Idempotently create:
      1. pgvector extension
      2. face_identities table
      3. HNSW index on the embedding column (inner-product ops)
    Safe to call on every startup.
    """
    await session.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    await session.execute(text("""
        CREATE TABLE IF NOT EXISTS face_identities (
            id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            label       VARCHAR(255) NOT NULL,
            embedding   VECTOR(512)  NOT NULL,
            created_at  TIMESTAMPTZ  DEFAULT now()
        )
    """))

    # HNSW is better than IVF for small-to-medium datasets (<1 M rows):
    # no training step, low latency, good recall at ef_search=64.
    await session.execute(text("""
        CREATE INDEX IF NOT EXISTS face_identities_hnsw
        ON face_identities
        USING hnsw (embedding vector_ip_ops)
        WITH (m = 16, ef_construction = 64)
    """))

    await session.commit()
    logger.info("pgvector schema ready.")


# ── Write ─────────────────────────────────────────────────────────────────────

async def enroll(
    session: AsyncSession,
    label: str,
    embedding: np.ndarray,          # shape (512,), L2-normalised
) -> FaceIdentity:
    """Insert a new face identity row and return it."""
    row = FaceIdentity(label=label, embedding=embedding)
    session.add(row)
    await session.flush()
    await session.refresh(row)
    logger.debug(f"Enrolled  label={label!r}  id={row.id}")
    return row


# ── Read ──────────────────────────────────────────────────────────────────────
async def search(
    session: AsyncSession,
    query_vec: np.ndarray,
    top_k: int | None = None,
) -> list[tuple[FaceIdentity, float]]:
    k = top_k or _settings.top_k

    vec_list = query_vec.flatten().tolist()
    vec_str = "[" + ",".join(str(x) for x in vec_list) + "]"

    result = await session.execute(
    text("""
        SELECT id, label, created_at,
               1 - (embedding <=> CAST(:vec AS vector)) AS similarity
        FROM face_identities
        ORDER BY embedding <=> CAST(:vec AS vector)
        LIMIT :k
    """),
    {"vec": vec_str, "k": k}
)

    rows = result.all()
    results = []
    for row in rows:
        face = FaceIdentity(
            id=row.id,
            label=row.label,
            created_at=row.created_at,
        )
        results.append((face, float(row.similarity)))
    return results

# ── Delete ────────────────────────────────────────────────────────────────────

async def delete_by_id(session: AsyncSession, face_id: uuid.UUID) -> bool:
    result = await session.execute(
        delete(FaceIdentity).where(FaceIdentity.id == face_id)
    )
    return result.rowcount > 0


async def delete_by_label(session: AsyncSession, label: str) -> int:
    result = await session.execute(
        delete(FaceIdentity).where(FaceIdentity.label == label)
    )
    return result.rowcount
