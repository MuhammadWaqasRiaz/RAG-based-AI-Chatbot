"""
Memory service — per-session conversation history for multi-turn Q&A.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Turn:
    """A single question-answer exchange."""
    question: str
    answer: str


class MemoryService:
    """Manages per-session conversation history."""

    def __init__(self) -> None:
        self._history: dict[str, list[Turn]] = defaultdict(list)

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        """Record a Q&A exchange for a session."""
        self._history[session_id].append(Turn(question=question, answer=answer))
        # Trim to max turns
        max_t = settings.memory_max_turns
        if len(self._history[session_id]) > max_t:
            self._history[session_id] = self._history[session_id][-max_t:]
        logger.debug(
            "Memory for '%s': %d turns stored.",
            session_id,
            len(self._history[session_id]),
        )

    def get_context(self, session_id: str) -> str:
        """
        Build a formatted string of recent conversation history.

        Returns:
            Formatted conversation history string, or empty string if none.
        """
        turns = self._history.get(session_id, [])
        if not turns:
            return ""

        parts: list[str] = ["Previous conversation:"]
        for i, turn in enumerate(turns, 1):
            parts.append(f"Q{i}: {turn.question}")
            # Truncate long answers in memory to save context window
            ans = turn.answer[:500] + "…" if len(turn.answer) > 500 else turn.answer
            parts.append(f"A{i}: {ans}")

        return "\n".join(parts)

    def get_turns(self, session_id: str) -> list[Turn]:
        """Return raw turn list for a session."""
        return list(self._history.get(session_id, []))

    def clear(self, session_id: str) -> None:
        """Clear history for a session."""
        self._history.pop(session_id, None)

    def turn_count(self, session_id: str) -> int:
        return len(self._history.get(session_id, []))


# Module-level singleton
memory_service = MemoryService()
