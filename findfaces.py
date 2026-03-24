#!/usr/bin/env python3
"""
findfaces — find and rank photos in a directory by face similarity.

Commands:
  index   Scan a directory and build/update the face index
  search  Find photos similar to a target face
  stats   Show index statistics
"""

import os
import sys
import sqlite3
import pickle
import time
from pathlib import Path

import click
import numpy as np
import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

_app = None  # lazy-loaded InsightFace app


def get_face_app():
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis
        _app = FaceAnalysis(allowed_modules=['detection', 'recognition'],
                            providers=['CPUExecutionProvider'])
        _app.prepare(ctx_id=0, det_size=(640, 640))
    return _app


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def open_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            filepath  TEXT NOT NULL,
            face_idx  INTEGER NOT NULL,
            encoding  BLOB NOT NULL,
            mtime     REAL NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_filepath ON faces(filepath)")
    conn.commit()
    return conn


def get_indexed_mtimes(conn: sqlite3.Connection) -> dict:
    """Return {filepath: mtime} for all already-indexed files."""
    rows = conn.execute("SELECT DISTINCT filepath, mtime FROM faces").fetchall()
    return {row[0]: row[1] for row in rows}


def delete_file_faces(conn: sqlite3.Connection, filepath: str):
    conn.execute("DELETE FROM faces WHERE filepath = ?", (filepath,))


def insert_face(conn: sqlite3.Connection, filepath: str, face_idx: int,
                encoding: np.ndarray, mtime: float):
    blob = pickle.dumps(encoding.astype(np.float32))
    conn.execute(
        "INSERT INTO faces (filepath, face_idx, encoding, mtime) VALUES (?,?,?,?)",
        (filepath, face_idx, blob, mtime)
    )


def load_all_encodings(conn: sqlite3.Connection):
    """Return list of (filepath, face_idx, encoding_array)."""
    rows = conn.execute("SELECT filepath, face_idx, encoding FROM faces").fetchall()
    return [(r[0], r[1], pickle.loads(r[2])) for r in rows]


# ---------------------------------------------------------------------------
# Image scanning
# ---------------------------------------------------------------------------

def iter_images(directory: str):
    for root, _, files in os.walk(directory):
        for fname in files:
            if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                yield os.path.join(root, fname)


def encode_faces(image_path: str):
    """
    Detect and return 512-dim InsightFace embeddings for all faces in image.
    Returns list of np.ndarray, or [] on failure / no faces.
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return []
        faces = get_face_app().get(img)
        return [f.embedding for f in faces if f.embedding is not None]
    except Exception:
        return []


def batch_cosine_distances(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Vectorised cosine distance between query and every row in matrix."""
    norms = np.linalg.norm(matrix, axis=1)
    q_norm = np.linalg.norm(query)
    sims = matrix @ query / (norms * q_norm + 1e-9)
    return 1.0 - sims


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------

@click.group(context_settings=dict(max_content_width=100, help_option_names=['-h', '--help']))
def cli():
    """findfaces — search a directory of photos by face similarity.

    \b
    Workflow:
      1. Build the index (first time ~hours, incremental re-runs are fast):
           python3 findfaces.py index ~/Pictures ~/faces.db
      2. Search by face:
           python3 findfaces.py search ~/me.jpg ~/faces.db
      3. Check index status:
           python3 findfaces.py stats ~/faces.db

    Run any command with --help for details and examples.
    """
    pass


@cli.command(short_help="DIRECTORY DB  Build/update the face index")
@click.argument("directory")
@click.argument("db")
@click.option("--force", is_flag=True, help="Re-index all files even if unchanged")
@click.option("--limit", default=0, help="Stop after N files (0=all), useful for testing")
def index(directory, db, force, limit):
    """Scan DIRECTORY and build/update the face index stored in DB.

    Both arguments are required.

    Each image is analysed for faces and the face embeddings are stored
    in DB (a local SQLite file). Files that have not changed since the
    last run are skipped automatically, so re-running after adding new
    photos only processes the new files.

    \b
    Examples:
      python3 findfaces.py index ~/Pictures ~/faces.db
      python3 findfaces.py index ~/Pictures/2024 ~/faces.db   # one year only
      python3 findfaces.py index ~/Pictures ~/faces.db --limit 50   # quick test
      python3 findfaces.py index ~/Pictures ~/faces.db --force      # re-index all
    """
    directory = os.path.expanduser(directory)
    if not os.path.isdir(directory):
        click.echo(f"Error: '{directory}' is not a directory.", err=True)
        sys.exit(1)

    conn = open_db(db)
    indexed = {} if force else get_indexed_mtimes(conn)

    all_images = list(iter_images(directory))
    if limit:
        all_images = all_images[:limit]
    total = len(all_images)
    click.echo(f"Found {total:,} images in {directory}")
    click.echo(f"DB: {db}")
    click.echo("Loading face model (downloads ~170 MB on first run)...")
    get_face_app()  # warm up before progress bar
    click.echo("Model ready.")

    processed = skipped = new_faces = errors = 0
    t_start = time.time()

    with click.progressbar(all_images, label="Indexing", width=50) as bar:
        for image_path in bar:
            try:
                mtime = os.path.getmtime(image_path)
            except OSError:
                errors += 1
                continue

            if not force and image_path in indexed and abs(indexed[image_path] - mtime) < 1:
                skipped += 1
                continue

            delete_file_faces(conn, image_path)
            encodings = encode_faces(image_path)
            for i, enc in enumerate(encodings):
                insert_face(conn, image_path, i, enc, mtime)

            new_faces += len(encodings)
            processed += 1

            if processed % 100 == 0:
                conn.commit()

    conn.commit()
    conn.close()

    elapsed = time.time() - t_start
    rate = processed / elapsed if elapsed > 0 else 0
    click.echo(
        f"\nDone in {elapsed:.1f}s ({rate:.1f} photos/s) — "
        f"processed {processed:,}, skipped {skipped:,}, "
        f"new faces {new_faces:,}, errors {errors:,}"
    )


@cli.command(short_help="TARGET DB  Find photos with a face similar to TARGET photo")
@click.argument("target")
@click.argument("db")
@click.option("--top", default=20, show_default=True, help="Number of results to return")
@click.option("--threshold", default=0.4, show_default=True,
              help="Max cosine distance to include. 0=identical face, 1=completely different. "
                   "Suggested ranges: <0.3 strong match, 0.3-0.4 likely match, >0.5 different person.")
def search(target, db, top, threshold):
    """Find photos similar to the face in TARGET, using index in DB.

    TARGET is a photo file containing the face to search for.
    DB is the index file previously built with `findfaces index`.
    The first detected face in TARGET is used as the query.
    Results are ranked by cosine distance -- lower means more similar.

    \b
    Examples:
      python3 findfaces.py search ~/me.jpg ~/faces.db
      python3 findfaces.py search ~/me.jpg ~/faces.db --top 50
      python3 findfaces.py search ~/me.jpg ~/faces.db --threshold 0.5   # broader
      python3 findfaces.py search ~/me.jpg ~/faces.db --threshold 0.25  # stricter
    """
    target = os.path.expanduser(target)
    if not os.path.isfile(target):
        click.echo(f"Error: '{target}' not found.", err=True)
        sys.exit(1)

    click.echo(f"Loading target: {target}")
    get_face_app()
    encodings = encode_faces(target)

    if not encodings:
        click.echo("No face detected in target image.", err=True)
        sys.exit(1)

    if len(encodings) > 1:
        click.echo(f"Found {len(encodings)} faces in target — using face #1.")

    target_enc = encodings[0].astype(np.float32)

    conn = open_db(db)
    all_faces = load_all_encodings(conn)
    conn.close()

    if not all_faces:
        click.echo("Index is empty. Run `findfaces index` first.", err=True)
        sys.exit(1)

    click.echo(f"Searching {len(all_faces):,} indexed faces...")

    matrix = np.array([row[2] for row in all_faces], dtype=np.float32)
    distances = batch_cosine_distances(matrix, target_enc)

    results = [
        (float(distances[i]), all_faces[i][0], all_faces[i][1])
        for i in range(len(all_faces))
        if distances[i] <= threshold
    ]
    results.sort(key=lambda x: x[0])

    if not results:
        click.echo(f"No matches found within threshold {threshold}.")
        click.echo("Try increasing --threshold (e.g. --threshold 0.6).")
        return

    click.echo(f"\nTop {min(top, len(results))} matches (threshold ≤ {threshold}):\n")
    click.echo(f"  {'Dist':>6}  {'Face':>4}  Path")
    click.echo(f"  {'-'*6}  {'-'*4}  {'-'*60}")
    for dist, filepath, face_idx in results[:top]:
        click.echo(f"  {dist:6.4f}  #{face_idx:<3}  {filepath}")

    if len(results) > top:
        click.echo(f"\n  ... and {len(results) - top} more within threshold.")


@cli.command(short_help="DB  Show index statistics (file count, face count, DB size)")
@click.argument("db")
def stats(db):
    """Show statistics for the face index in DB.

    \b
    Example:
      python3 findfaces.py stats ~/faces.db
    """
    if not os.path.isfile(db):
        click.echo(f"No index found at {db}. Run `findfaces index` first.")
        return

    conn = open_db(db)
    n_faces = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    n_files = conn.execute("SELECT COUNT(DISTINCT filepath) FROM faces").fetchone()[0]
    n_multi = conn.execute(
        "SELECT COUNT(*) FROM (SELECT filepath FROM faces GROUP BY filepath HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    conn.close()

    size_mb = os.path.getsize(db) / 1_048_576

    click.echo(f"Database : {db}")
    click.echo(f"Size     : {size_mb:.1f} MB")
    click.echo(f"Files    : {n_files:,}")
    click.echo(f"Faces    : {n_faces:,}")
    click.echo(f"Multi-face photos: {n_multi:,}")


if __name__ == "__main__":
    cli()
