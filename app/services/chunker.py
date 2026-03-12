"""
Text chunker — splits raw text into semantic chunks for embedding.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class TextChunker:
    """Wraps RecursiveCharacterTextSplitter with project-wide defaults."""

    def __init__(self) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )

    def chunk(self, text: str) -> list[str]:
        """
        Split *text* into overlapping chunks.

        Returns:
            List of chunk strings.
        """
        chunks = self._splitter.split_text(text)
        logger.info(
            "Split text (%d chars) into %d chunks (size=%d, overlap=%d)",
            len(text),
            len(chunks),
            settings.chunk_size,
            settings.chunk_overlap,
        )
        return chunks


# Module-level singleton
text_chunker = TextChunker()
