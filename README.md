# Grabpic

Intelligent Identity & Retrieval Engine for high-volume event photography.

## What This Project Solves

- Crawls image storage and ingests raw data.
- Detects multiple faces per image and transforms each unique person into an internal `grab_id`.
- Persists many-to-many mapping between images and identities.
- Supports selfie-based authentication ("Selfie-as-a-Key").
- Returns authorized image set for a matched identity.

## Tech Stack

- Python + FastAPI
- SQLAlchemy (works with SQLite by default, Postgres via env)
- `insightface` + `onnxruntime` for face detection + embeddings
- JWT for selfie-auth session authorization

## Ubuntu Note (No dlib Needed)

This project uses `insightface` instead of `face_recognition` to avoid `dlib` build issues on newer Ubuntu/Python versions.
On first run, the face model may be downloaded automatically.

## Project Structure

```
app/
  api/routes/      # Endpoints
  core/            # Config, DB, security, errors
  models/          # SQLAlchemy entities
  schemas/         # API contracts
  services/        # Discovery + auth business logic
  utils/           # File scanning and hashing helpers
docs/
  architecture.md
  grabpic.postman_collection.json
tests/
```

## Setup

1. Create environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Copy env file and edit values:

```bash
cp .env.example .env
```

3. Place event photos inside `data/images` or any custom folder.

4. Run API:

```bash
uvicorn app.main:app --reload
```

5. Open docs:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## API Endpoints

- `GET /api/v1/health`
- `POST /api/v1/discovery/crawl`
- `POST /api/v1/auth/selfie`
- `GET /api/v1/grabs/{grab_id}/images`
- `GET /api/v1/me/images` (Bearer token required)

## Quick cURL Flow

1. Crawl storage:

```bash
curl -X POST "http://localhost:8000/api/v1/discovery/crawl" \
  -H "Content-Type: application/json" \
  -d '{"storage_path":"./data/images","recursive":true}'
```

2. Selfie auth:

```bash
curl -X POST "http://localhost:8000/api/v1/auth/selfie" \
  -F "file=@./selfie.jpg"
```

3. Use returned token to fetch your images:

```bash
curl "http://localhost:8000/api/v1/me/images" \
  -H "Authorization: Bearer <ACCESS_TOKEN>"
```

## Running Tests

```bash
pytest -q
```

## Notes

- The service stores embeddings in JSON for portability.
- For production scale, migrate embeddings to a vector extension (for example `pgvector`) and add ANN indexing.
- `FACE_MATCH_THRESHOLD` controls strictness of identity matching (cosine distance). Start around `0.65` for general event photos.
- `FACE_DETECTION_MODEL` defaults to `buffalo_l` (InsightFace model name).
