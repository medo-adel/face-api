# face_store_service.py — enrolled-person storage for 1:N face identification.
#
# Stores ONLY embeddings (128 floats per sample) in SQLite — never the raw
# photos.  Embeddings are biometric data: keep the DB file private, back it
# up encrypted, and delete a person when consent is withdrawn
# (DELETE /api/v1/faces/persons/<person_id>).
import os
import sqlite3
import threading
import time

import numpy as np

from face_verify.services.fast_face_service import (
    COSINE_THRESHOLD,
    cosine_similarity,
    cosine_to_similarity,
)

_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "..", "..", "data", "faces.db")
_lock = threading.Lock()


def db_path() -> str:
    configured = os.environ.get("FACE_DB_PATH")
    if configured:
        return configured
    if os.environ.get("VERCEL"):
        # Vercel functions have a read-only filesystem except /tmp, and /tmp
        # is ephemeral per instance: enrollments survive only while the
        # instance stays warm.  For durable storage point FACE_DB_PATH at a
        # persistent volume (Docker/VPS) or move the store to a hosted DB.
        return "/tmp/faces.db"
    return os.path.normpath(_DEFAULT_DB)


def _connect(path: str | None = None) -> sqlite3.Connection:
    target = path or db_path()
    if target != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS persons (
            person_id TEXT PRIMARY KEY,
            name TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS face_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
            embedding BLOB NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    return conn


def _validate_person_id(person_id: str) -> str:
    person_id = (person_id or "").strip()
    if not person_id or len(person_id) > 128:
        raise ValueError("person_id is required (max 128 characters)")
    return person_id


def enroll_person(person_id: str, embeddings: list[np.ndarray], name: str | None = None,
                  *, replace: bool = False, path: str | None = None) -> dict:
    """Enroll (or add samples to) a person from precomputed embeddings."""
    person_id = _validate_person_id(person_id)
    if not embeddings:
        raise ValueError("at least one face image is required")
    now = time.time()
    with _lock, _connect(path) as conn:
        if replace:
            conn.execute("DELETE FROM face_samples WHERE person_id = ?", (person_id,))
        conn.execute(
            """
            INSERT INTO persons (person_id, name, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(person_id) DO UPDATE SET
                name = COALESCE(excluded.name, persons.name),
                updated_at = excluded.updated_at
            """,
            (person_id, name, now, now),
        )
        for embedding in embeddings:
            vector = np.asarray(embedding, dtype=np.float32).flatten()
            norm = float(np.linalg.norm(vector))
            if norm:
                vector = vector / norm
            conn.execute(
                "INSERT INTO face_samples (person_id, embedding, created_at) VALUES (?, ?, ?)",
                (person_id, vector.tobytes(), now),
            )
        count = conn.execute(
            "SELECT COUNT(*) AS c FROM face_samples WHERE person_id = ?", (person_id,)
        ).fetchone()["c"]
    return {"person_id": person_id, "name": name, "samples": int(count), "enrolled": True}


def list_persons(path: str | None = None) -> list[dict]:
    with _lock, _connect(path) as conn:
        rows = conn.execute(
            """
            SELECT p.person_id, p.name, p.created_at, p.updated_at,
                   COUNT(s.id) AS samples
            FROM persons p LEFT JOIN face_samples s ON s.person_id = p.person_id
            GROUP BY p.person_id ORDER BY p.person_id
            """
        ).fetchall()
    return [dict(row) for row in rows]


def delete_person(person_id: str, path: str | None = None) -> bool:
    person_id = _validate_person_id(person_id)
    with _lock, _connect(path) as conn:
        conn.execute("DELETE FROM face_samples WHERE person_id = ?", (person_id,))
        cursor = conn.execute("DELETE FROM persons WHERE person_id = ?", (person_id,))
        return cursor.rowcount > 0


def identify(embedding: np.ndarray, *, top_k: int = 5,
             threshold: float = COSINE_THRESHOLD, path: str | None = None) -> dict:
    """1:N identification: best sample score per enrolled person, ranked."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    top_k = max(1, min(int(top_k), 50))
    probe = np.asarray(embedding, dtype=np.float32).flatten()
    with _lock, _connect(path) as conn:
        rows = conn.execute(
            """
            SELECT p.person_id, p.name, s.embedding
            FROM persons p JOIN face_samples s ON s.person_id = p.person_id
            """
        ).fetchall()
    best: dict[str, dict] = {}
    for row in rows:
        stored = np.frombuffer(row["embedding"], dtype=np.float32)
        score = cosine_similarity(probe, stored)
        current = best.get(row["person_id"])
        if current is None or score > current["cosine_score"]:
            best[row["person_id"]] = {
                "person_id": row["person_id"],
                "name": row["name"],
                "cosine_score": round(score, 4),
                "similarity_percentage": cosine_to_similarity(score, threshold),
            }
    matches = sorted(best.values(), key=lambda m: m["cosine_score"], reverse=True)[:top_k]
    top = matches[0] if matches else None
    recognized = bool(top and top["cosine_score"] >= threshold)
    return {
        "recognized": recognized,
        "person_id": top["person_id"] if recognized else None,
        "name": top["name"] if recognized else None,
        "matches": matches,
        "threshold": round(float(threshold), 4),
        "enrolled_persons": len(best),
        "model": "SFace",
        "detector_backend": "YuNet",
    }
