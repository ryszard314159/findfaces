# Design Document: Find Faces

An app to search a local directory tree to find and rank pictures
with faces similar to a provided target photo.

## 1. Project Vision
Fully local, private face similarity search over a large personal photo library.
No cloud, no upload, runs on CPU.

## 2. Technical Stack
- **Python 3.11+**
- `face_recognition` (dlib under the hood) — detection + 128-dim embeddings
- `numpy` — vectorised cosine distance
- `sqlite3` (stdlib) — embedded index storage
- `click` — CLI framework

## 3. Architecture

### CLI Commands
```
findfaces index [DIRECTORY]   Build/update the face index (default: ~/Pictures)
findfaces search TARGET       Find photos similar to the face in TARGET
findfaces stats               Show index statistics
```

### Index Storage (`~/.findfaces.db`)
SQLite table `faces`:
| column   | type    | description                          |
|----------|---------|--------------------------------------|
| filepath | TEXT    | absolute path to image               |
| face_idx | INTEGER | face number within image (0-based)   |
| encoding | BLOB    | pickled 128-dim numpy float64 array  |
| mtime    | REAL    | file modification time (skip re-index if unchanged) |

### Similarity
`face_recognition.face_distance()` returns Euclidean distance in 128-dim space.
Typical thresholds: < 0.4 = strong match, 0.4–0.55 = likely match, > 0.6 = different person.

### Detection Models
- `hog` (default) — fast, CPU-only, good for well-lit frontal faces
- `cnn` — more accurate, slower without GPU

## 4. Incrementalism
- Files already indexed with matching mtime are skipped — safe to re-run
- `--force` flag re-indexes everything
- Commits to DB every 100 files to avoid data loss on interruption

## 5. Planned: PWA Frontend
A FastAPI backend exposing:
- `POST /search` — accepts image, returns ranked results
- `GET /stats` — index stats

Vanilla JS PWA frontend for browsing results visually.

## 6. Scale
- Tested target: ~71,000 photos in `~/Pictures/`
- At ~100ms/photo (hog, CPU), full index takes ~2 hours
- Incremental re-runs are fast (only new/changed files)
