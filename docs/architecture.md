# Grabpic Architecture

## High-Level Flow

1. Discovery endpoint crawls a storage path for image files.
2. Each image is passed through face detection + embedding extraction.
3. Every embedding is matched against known identities using cosine distance.
4. New face -> new `grab_id`; known face -> existing `grab_id`.
5. Image-to-many-identity mappings are persisted in relational tables.
6. Selfie authentication matches uploaded face and returns JWT authorizer token.
7. Retrieval endpoint uses token (`grab_id`) to return authorized image set.

## Components

- API Layer: FastAPI route modules for discovery, auth, retrieval, health.
- Service Layer: DiscoveryService, AuthService, FaceEngine.
- Data Layer: SQLAlchemy models + relational schema.

## Database Schema

### `images`
- `id` (UUID string, PK)
- `file_name`
- `storage_path`
- `checksum` (unique)
- `created_at`

### `identities`
- `id` (int, PK)
- `grab_id` (unique, indexed)
- `embedding` (JSON float vector)
- `created_at`

### `image_identities`
- `id` (int, PK)
- `image_id` (FK -> images.id)
- `identity_id` (FK -> identities.id)
- `box_top`, `box_right`, `box_bottom`, `box_left`
- `match_distance`
- `created_at`

This enables many-to-many mapping between images and identities, while preserving per-face bounding box information.

## Matching Strategy

- Face embeddings are generated with `insightface`.
- Matching metric is cosine distance over normalized embeddings.
- Configurable threshold (`FACE_MATCH_THRESHOLD`) controls strictness.
- Matched identities update their template embedding gradually for better cross-photo consistency.
- Grab IDs are generated sequentially as `GRAB-000001`, `GRAB-000002`, etc.
