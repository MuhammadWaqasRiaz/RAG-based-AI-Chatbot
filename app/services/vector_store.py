"""
Vector store — session-based FAISS index manager.

Each upload or URL scrape gets its own FAISS index keyed by a UUID.
Indices are held in-memory and lost on server restart.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import faiss
import numpy as np

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SessionData:
    """Metadata and FAISS index for a single session."""
    session_id: str
    source_type: str                     # "document" | "website"
    source_names: list[str]
    chunks: list[str]                    # ordered text chunks
    index: faiss.IndexFlatIP             # FAISS inner-product index
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class VectorStore:
    """Manages multiple per-session FAISS indices."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionData] = {}

    # ── Session lifecycle ─────────────────────────────────────────────────

    def create_session(
        self,
        source_type: str,
        source_names: list[str],
        chunks: list[str],
        embeddings: np.ndarray,
    ) -> str:
        session_id = uuid.uuid4().hex[:12]
        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        self._sessions[session_id] = SessionData(
            session_id=session_id,
            source_type=source_type,
            source_names=source_names,
            chunks=chunks,
            index=index,
        )
        logger.info(
            "Session '%s' created: %d chunks, dim=%d, source=%s",
            session_id, len(chunks), dimension, source_names,
        )
        return session_id

    def delete_session(self, session_id: str) -> bool:
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info("Session '%s' deleted.", session_id)
            return True
        return False

    # ── Single-session search ─────────────────────────────────────────────

    def search(
        self,
        session_id: str,
        query_embedding: np.ndarray,
        top_k: Optional[int] = None,
    ) -> list[tuple[str, float, str]]:
        """
        Retrieve top-k chunks from one session.

        Returns:
            List of (chunk_text, score, source_name) tuples.
        """
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        k = min(top_k or settings.faiss_top_k, len(session.chunks))
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        distances, indices = session.index.search(query_embedding, k)
        source_label = ", ".join(
            n.split("/")[-1].split("\\")[-1] for n in session.source_names
        )

        results: list[tuple[str, float, str]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            results.append((session.chunks[idx], float(dist), source_label))

        return results

    # ── Multi-session search ──────────────────────────────────────────────

    def search_multiple(
        self,
        session_ids: list[str],
        query_embedding: np.ndarray,
        top_k: Optional[int] = None,
    ) -> dict[str, list[tuple[str, float, str]]]:
        """
        Search across multiple sessions independently.

        Returns:
            Dict mapping session_id → list of (chunk_text, score, source_name).
        """
        results: dict[str, list[tuple[str, float, str]]] = {}
        for sid in session_ids:
            try:
                results[sid] = self.search(sid, query_embedding, top_k)
            except KeyError:
                logger.warning("Session '%s' not found during multi-search.", sid)
                continue
        return results

    # ── Get all chunks (for reports) ──────────────────────────────────────

    def get_all_chunks(self, session_id: str) -> list[tuple[str, str]]:
        """
        Return all chunks for a session (no similarity filter).

        Returns:
            List of (chunk_text, source_name) tuples.
        """
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        source_label = ", ".join(
            n.split("/")[-1].split("\\")[-1] for n in session.source_names
        )
        return [(chunk, source_label) for chunk in session.chunks]

    # ── Inspection ────────────────────────────────────────────────────────

    def get_session(self, session_id: str) -> Optional[SessionData]:
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[SessionData]:
        return list(self._sessions.values())

    @property
    def session_count(self) -> int:
        return len(self._sessions)


# Module-level singleton
vector_store = VectorStore()
