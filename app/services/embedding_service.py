"""
Embedding service — singleton wrapper around sentence-transformers with GPU support.
"""

from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Lazy-loading embedding model manager with optional GPU."""

    def __init__(self) -> None:
        self._model: SentenceTransformer | None = None
        self._device: str = "cpu"

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Pre-load the model (called during app startup)."""
        if self._model is None:
            # Determine device
            if settings.gpu_enabled and torch.cuda.is_available():
                self._device = "cuda"
                logger.info("GPU detected: %s", torch.cuda.get_device_name(0))
            else:
                self._device = "cpu"
                if settings.gpu_enabled:
                    logger.info("GPU requested but not available — using CPU.")

            logger.info(
                "Loading embedding model '%s' on %s …",
                settings.embedding_model,
                self._device,
            )
            self._model = SentenceTransformer(
                settings.embedding_model,
                device=self._device,
            )
            logger.info("Embedding model loaded successfully on %s.", self._device)

    @property
    def dimension(self) -> int:
        self.load_model()
        assert self._model is not None
        return self._model.get_sentence_embedding_dimension()  # type: ignore[return-value]

    @property
    def device(self) -> str:
        return self._device

    @property
    def gpu_available(self) -> bool:
        return torch.cuda.is_available()

    # ── Encoding ──────────────────────────────────────────────────────────

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode strings into normalized embeddings."""
        self.load_model()
        assert self._model is not None

        embeddings = self._model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            device=self._device,
        )
        logger.debug("Encoded %d texts → shape %s", len(texts), embeddings.shape)
        return np.asarray(embeddings, dtype=np.float32)


# Module-level singleton
embedding_service = EmbeddingService()
