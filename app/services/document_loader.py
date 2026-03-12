"""
Document loader — extracts raw text from PDF, DOCX, and TXT files.
"""

from __future__ import annotations

import io
from pathlib import Path

from PyPDF2 import PdfReader
from docx import Document as DocxDocument

from app.core.logging import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    """Stateless text extractor for supported file types."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

    # ── Public API ────────────────────────────────────────────────────────

    async def load(self, filename: str, content: bytes) -> str:
        """
        Extract text from a file's raw bytes.

        Args:
            filename: Original filename (used to determine extension).
            content:  Raw file bytes.

        Returns:
            Extracted text as a single string.

        Raises:
            ValueError: If the file type is unsupported.
        """
        ext = Path(filename).suffix.lower()

        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )

        extractor = {
            ".pdf": self._extract_pdf,
            ".docx": self._extract_docx,
            ".txt": self._extract_txt,
        }[ext]

        text = extractor(content)
        logger.info("Extracted %d characters from '%s'", len(text), filename)
        return text

    # ── Private extractors ────────────────────────────────────────────────

    @staticmethod
    def _extract_pdf(content: bytes) -> str:
        reader = PdfReader(io.BytesIO(content))
        pages: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                pages.append(page_text)
        return "\n\n".join(pages)

    @staticmethod
    def _extract_docx(content: bytes) -> str:
        doc = DocxDocument(io.BytesIO(content))
        return "\n\n".join(
            para.text for para in doc.paragraphs if para.text.strip()
        )

    @staticmethod
    def _extract_txt(content: bytes) -> str:
        return content.decode("utf-8", errors="replace")


# Module-level singleton
document_loader = DocumentLoader()
