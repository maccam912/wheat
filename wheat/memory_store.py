"""Memory store: SQLite for structured data + in-memory numpy for vector search.

Deliberately simple. No external vector DB — for hundreds to low-thousands
of memories, in-memory numpy cosine similarity is faster (~0.1ms) and simpler
than a network round-trip. The all-MiniLM-L6-v2 model runs locally in ~2ms
per embedding. Total pre-filter cost: ~2ms, zero API calls, zero tokens.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import numpy as np
from sentence_transformers import SentenceTransformer

from wheat.models import EssentialNote, Memory, MemoryType

if TYPE_CHECKING:
    from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 dimensions, ~80MB, fast
MAX_MEMORIES = 500


# ---------------------------------------------------------------------------
# Conflict resolver
# ---------------------------------------------------------------------------


class MemoryConflictResolver:
    """Handles when a new memory contradicts an existing one."""

    def resolve(
        self,
        new_type: str,
        existing: list[tuple[Memory, float]],
    ) -> str:
        """Returns: 'add', 'replace', or 'skip'."""
        if not existing:
            return "add"

        best_match, score = existing[0]

        # Very high similarity + same type = likely an update
        if score > 0.80 and best_match.type.value == new_type:
            return "replace"

        # Moderate similarity = might be related but different
        if score > 0.60:
            return "add"

        return "add"


# ---------------------------------------------------------------------------
# Memory store
# ---------------------------------------------------------------------------


class MemoryStore:
    """SQLite + in-memory numpy vector store for semantic memory search."""

    def __init__(self, db_path: str = "memories.db") -> None:
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()
        self._embedder = SentenceTransformer(_EMBEDDING_MODEL)
        # In-memory index for fast search (rebuilt from DB on startup)
        self._vectors: dict[str, NDArray[np.float32]] = {}
        self._load_vectors()

    # ── Schema ────────────────────────────────────────────────────

    def _init_schema(self) -> None:
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                match_text TEXT NOT NULL,
                content TEXT NOT NULL,
                hint TEXT NOT NULL,
                importance REAL DEFAULT 0.5,
                created_at TEXT NOT NULL,
                last_accessed TEXT,
                access_count INTEGER DEFAULT 0,
                expires_at TEXT,
                embedding BLOB NOT NULL
            )
        """)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS essential_notes (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                times_shown INTEGER DEFAULT 0,
                times_helpful INTEGER DEFAULT 0
            )
        """)
        self.db.commit()

    def _load_vectors(self) -> None:
        """Load all embeddings into memory for fast numpy search."""
        rows = self.db.execute("SELECT id, embedding FROM memories").fetchall()
        for row_id, emb_blob in rows:
            self._vectors[row_id] = np.frombuffer(emb_blob, dtype=np.float32).copy()

    # ── Write ─────────────────────────────────────────────────────

    def store(self, memory: Memory) -> str:
        """Store a memory. Returns the memory ID."""
        embedding = self._embedder.encode(memory.match_text).astype(np.float32)

        self.db.execute(
            """INSERT OR REPLACE INTO memories
               (id, type, match_text, content, hint, importance,
                created_at, last_accessed, access_count, expires_at, embedding)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                memory.id,
                memory.type.value,
                memory.match_text,
                memory.content,
                memory.hint,
                memory.importance,
                memory.created_at.isoformat(),
                memory.last_accessed.isoformat() if memory.last_accessed else None,
                memory.access_count,
                memory.expires_at.isoformat() if memory.expires_at else None,
                embedding.tobytes(),
            ),
        )
        self.db.commit()
        self._vectors[memory.id] = embedding
        return memory.id

    # ── Read / Search ─────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 3,
        threshold: float = 0.45,
        memory_types: list[MemoryType] | None = None,
    ) -> list[tuple[Memory, float]]:
        """Semantic search against stored memories.

        Returns list of (Memory, similarity_score) tuples.

        This is the hot path — runs on every user message.
        Cost: ~2ms for embedding + ~0.1ms for numpy cosine similarity.
        Zero LLM tokens.
        """
        if not self._vectors:
            return []

        query_vec = self._embedder.encode(query).astype(np.float32)

        # Cosine similarity against all stored vectors
        ids = list(self._vectors.keys())
        matrix = np.stack([self._vectors[i] for i in ids])
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec)
        # Guard against zero norms
        norms = np.where(norms == 0, 1e-10, norms)
        similarities = np.dot(matrix, query_vec) / norms

        # Filter by threshold and sort
        matches = [
            (ids[i], float(similarities[i]))
            for i in range(len(ids))
            if similarities[i] >= threshold
        ]
        matches.sort(key=lambda x: x[1], reverse=True)
        matches = matches[:top_k]

        if not matches:
            return []

        # Fetch full memory objects for matches only
        results: list[tuple[Memory, float]] = []
        now = datetime.now(timezone.utc)
        for mem_id, score in matches:
            row = self.db.execute(
                "SELECT * FROM memories WHERE id = ?", (mem_id,)
            ).fetchone()
            if not row:
                continue

            memory = self._row_to_memory(row)

            # Skip expired memories
            if memory.expires_at and memory.expires_at < now:
                continue

            # Filter by type if specified
            if memory_types and memory.type not in memory_types:
                continue

            # Boost score by importance
            adjusted_score = score * (0.7 + 0.3 * memory.importance)
            results.append((memory, adjusted_score))

        return results

    def get(self, memory_id: str) -> Memory | None:
        """Get full memory by ID. Updates access metadata."""
        row = self.db.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if not row:
            return None

        # Update access tracking
        self.db.execute(
            """UPDATE memories SET last_accessed = ?, access_count = access_count + 1
               WHERE id = ?""",
            (datetime.now(timezone.utc).isoformat(), memory_id),
        )
        self.db.commit()

        return self._row_to_memory(row)

    def count(self) -> int:
        """Return the total number of stored memories."""
        row = self.db.execute("SELECT COUNT(*) FROM memories").fetchone()
        return row[0] if row else 0

    def delete(self, memory_id: str) -> bool:
        """Delete a single memory by ID."""
        deleted = self.db.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        ).rowcount
        self.db.commit()
        self._vectors.pop(memory_id, None)
        return deleted > 0

    # ── Maintenance ───────────────────────────────────────────────

    def forget_old(
        self, max_age_days: int = 90, min_importance: float = 0.3
    ) -> int:
        """Prune low-importance memories older than max_age_days."""
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=max_age_days)
        ).isoformat()
        deleted = self.db.execute(
            "DELETE FROM memories WHERE created_at < ? AND importance < ?",
            (cutoff, min_importance),
        ).rowcount
        self.db.commit()
        if deleted:
            remaining = {
                r[0] for r in self.db.execute("SELECT id FROM memories")
            }
            self._vectors = {
                k: v for k, v in self._vectors.items() if k in remaining
            }
        return deleted

    def prune_least_important(self, keep: int = 400) -> int:
        """Remove least-important memories to enforce a hard cap."""
        total = self.count()
        if total <= keep:
            return 0

        # Keep the N most important (breaking ties by recency)
        to_delete = self.db.execute(
            """SELECT id FROM memories
               ORDER BY importance ASC, created_at ASC
               LIMIT ?""",
            (total - keep,),
        ).fetchall()

        ids_to_delete = [r[0] for r in to_delete]
        placeholders = ",".join("?" * len(ids_to_delete))
        self.db.execute(
            f"DELETE FROM memories WHERE id IN ({placeholders})",  # noqa: S608
            ids_to_delete,
        )
        self.db.commit()

        for mid in ids_to_delete:
            self._vectors.pop(mid, None)

        return len(ids_to_delete)

    # ── Essential Notes ───────────────────────────────────────────

    def get_essential_notes(self) -> list[EssentialNote]:
        """Fetch all stored essential notes."""
        rows = self.db.execute(
            "SELECT id, content, times_shown, times_helpful FROM essential_notes"
        ).fetchall()
        return [
            EssentialNote(
                id=r[0], content=r[1], times_shown=r[2], times_helpful=r[3]
            )
            for r in rows
        ]

    def add_essential_note(self, content: str) -> str:
        """Add a new essential note. Max 10. Returns the ID."""
        current_count = self.db.execute("SELECT COUNT(*) FROM essential_notes").fetchone()[0]
        if current_count >= 10:
            raise ValueError("Maximum of 10 essential notes reached. Please remove one first.")
        note_id = str(uuid.uuid4())[:6]  # 6 char ID
        self.db.execute(
            "INSERT INTO essential_notes (id, content) VALUES (?, ?)",
            (note_id, content)
        )
        self.db.commit()
        return note_id

    def remove_essential_note(self, note_id: str) -> bool:
        """Remove an essential note by ID."""
        deleted = self.db.execute(
            "DELETE FROM essential_notes WHERE id = ?", (note_id,)
        ).rowcount
        self.db.commit()
        return deleted > 0

    def record_notes_shown(self, note_ids: list[str]) -> None:
        """Increment times_shown for the given note IDs."""
        if not note_ids:
            return
        placeholders = ",".join("?" * len(note_ids))
        self.db.execute(
            f"UPDATE essential_notes SET times_shown = times_shown + 1 WHERE id IN ({placeholders})",  # noqa: S608
            note_ids
        )
        self.db.commit()

    def record_notes_helpful(self, note_ids: list[str]) -> None:
        """Increment times_helpful for the given note IDs."""
        if not note_ids:
            return
        placeholders = ",".join("?" * len(note_ids))
        self.db.execute(
            f"UPDATE essential_notes SET times_helpful = times_helpful + 1 WHERE id IN ({placeholders})",  # noqa: S608
            note_ids
        )
        self.db.commit()

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _row_to_memory(row: tuple) -> Memory:  # type: ignore[type-arg]
        """Convert a DB row tuple to a Memory object."""

        def _parse_dt(val: str | None) -> datetime | None:
            if val is None:
                return None
            dt = datetime.fromisoformat(val)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt

        return Memory(
            id=row[0],
            type=MemoryType(row[1]),
            match_text=row[2],
            content=row[3],
            hint=row[4],
            importance=row[5],
            created_at=_parse_dt(row[6]) or datetime.now(timezone.utc),
            last_accessed=_parse_dt(row[7]),
            access_count=row[8],
            expires_at=_parse_dt(row[9]),
        )

    @staticmethod
    def generate_id() -> str:
        """Generate a short unique ID for a new memory."""
        return str(uuid.uuid4())[:8]

    def close(self) -> None:
        """Close the database connection."""
        self.db.close()
