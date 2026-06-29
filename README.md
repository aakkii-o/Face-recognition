# Face Detection System

**Three jobs. Three files.**

```
camera.py  ──JPEG frame──►  /detect       ──►  MTCNN            bounding boxes
                             /faces/enroll  ──►  MTCNN → ArcFace → pgvector INSERT
                             /faces/recognize►  MTCNN → ArcFace → pgvector SEARCH
```

---

## The three services

| File | Job | Model |
|------|-----|-------|
| `app/services/detection.py` | Detect faces in a frame, return crops + boxes | MTCNN (facenet-pytorch) |
| `app/services/embedding.py` | Turn a face crop into a 512-d vector | ArcFace buffalo_l (InsightFace) |
| `app/services/vector_store.py` | Store and search vectors | pgvector (HNSW index) |

---

## Quick start

```bash
# 1. Start Postgres with pgvector
docker compose up -d

# 2. Install Python deps
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure
cp .env.example .env        # edit DATABASE_URL if needed

# 4. Start the API (schema auto-creates on first run)
uvicorn app.main:app --reload

# 5. Open your camera
python camera.py --mode detect           # see bounding boxes only
python camera.py --mode enroll  --label "Alice"   # press E to enroll a frame
python camera.py --mode recognize        # live recognition
```

Swagger UI → http://localhost:8000/docs

---

## How the cosine search works

ArcFace embeddings are **L2-normalised** (unit vectors).  
pgvector's `<#>` operator computes the **negative inner product**.  
For unit vectors: `inner_product(a, b) = cos(θ)`.

So ordering by `<#>` gives us cosine similarity search for free,  
with a HNSW index for sub-millisecond queries up to ~1 M rows.

Similarity is mapped from `[−1, 1]` → `[0, 1]`:
```
similarity = (1 + inner_product) / 2
```

Set `RECOGNITION_THRESHOLD` in `.env` (default `0.50`).  
Typical values: `0.45` permissive · `0.50` balanced · `0.60` strict.

---

## Project layout

```
face_system/
├── camera.py                    ← real-time webcam client
├── app/
│   ├── main.py                  ← FastAPI app + lifespan bootstrap
│   ├── core/
│   │   ├── config.py            ← settings (pydantic-settings)
│   │   ├── db.py                ← async SQLAlchemy engine
│   │   └── utils.py             ← image decode helper
│   ├── models/
│   │   ├── face_identity.py     ← ORM model (VECTOR(512) column)
│   │   └── schemas.py           ← Pydantic request/response schemas
│   ├── services/
│   │   ├── detection.py         ← Job 1: MTCNN detection
│   │   ├── embedding.py         ← Job 2: ArcFace 512-d embedding
│   │   └── vector_store.py      ← Job 3: pgvector enroll + search
│   └── api/routes/faces.py      ← all API routes
├── docker-compose.yml           ← pgvector/pgvector:pg16
├── requirements.txt
└── .env.example
```
