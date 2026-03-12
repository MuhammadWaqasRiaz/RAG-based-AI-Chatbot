"""
RAG service — orchestrates retrieval-augmented generation.

Supports: single-session Q&A with memory, multi-session comparison, report generation.
"""

from __future__ import annotations

from app.core.logging import get_logger
from app.models.schemas import AnswerResponse, CompareResponse, SourceChunk
from app.services.embedding_service import embedding_service
from app.services.llm_service import llm_service
from app.services.memory_service import memory_service
from app.services.vector_store import vector_store

logger = get_logger(__name__)


class RAGService:
    """High-level orchestration for all RAG workflows."""

    # ── Single-session Q&A with memory ────────────────────────────────────

    async def ask(self, session_id: str, question: str) -> AnswerResponse:
        """
        Full RAG pipeline with conversation memory:
          1. Embed the question.
          2. Retrieve top-k chunks from the session's FAISS index.
          3. Get conversation memory.
          4. Build context + send to LLM.
          5. Store turn in memory.
          6. Return structured answer.
        """
        logger.info("RAG query on session '%s': %s", session_id, question[:80])

        # 1 — Embed question
        query_vector = embedding_service.encode([question])

        # 2 — Retrieve relevant chunks
        results = vector_store.search(session_id, query_vector)

        # 3 — Get memory context
        memory_context = memory_service.get_context(session_id)
        memory_turns = memory_service.turn_count(session_id)

        # 4 — Build context
        context_parts: list[str] = []
        sources: list[SourceChunk] = []
        for idx, (chunk_text, score, source) in enumerate(results, 1):
            context_parts.append(f"[{idx}] {chunk_text}")
            sources.append(SourceChunk(text=chunk_text, score=score, source=source))

        context = "\n\n".join(context_parts)

        # 5 — Generate answer (with memory)
        answer = await llm_service.generate(
            context=context,
            question=question,
            memory=memory_context,
        )

        # 6 — Store in memory
        memory_service.add_turn(session_id, question, answer)

        logger.info("Answer generated (%d chars, %d sources, %d memory turns).",
                     len(answer), len(sources), memory_turns)

        return AnswerResponse(
            session_id=session_id,
            question=question,
            answer=answer,
            sources=sources,
            memory_used=memory_turns,
        )

    # ── Multi-session comparison ──────────────────────────────────────────

    async def compare(self, session_ids: list[str], question: str) -> CompareResponse:
        """
        Compare content across multiple sessions:
          1. Embed the question.
          2. Retrieve top chunks from each session.
          3. Group context by source.
          4. Send to LLM with comparison prompt.
        """
        logger.info("Comparison across %d sessions: %s", len(session_ids), question[:80])

        query_vector = embedding_service.encode([question])

        # Search all sessions
        multi_results = vector_store.search_multiple(session_ids, query_vector)

        # Build per-source contexts
        contexts_by_source: dict[str, str] = {}
        all_sources: list[SourceChunk] = []

        for sid, results in multi_results.items():
            session = vector_store.get_session(sid)
            source_label = ", ".join(
                n.split("/")[-1].split("\\")[-1] for n in (session.source_names if session else [sid])
            )

            chunks_text: list[str] = []
            for chunk_text, score, source in results:
                chunks_text.append(chunk_text)
                all_sources.append(SourceChunk(text=chunk_text, score=score, source=source_label))

            contexts_by_source[source_label] = "\n\n".join(chunks_text)

        # Generate comparison
        answer = await llm_service.generate_comparison(contexts_by_source, question)

        return CompareResponse(
            session_ids=session_ids,
            question=question,
            answer=answer,
            sources=all_sources,
        )

    # ── Report generation ─────────────────────────────────────────────────

    async def generate_report(
        self,
        session_ids: list[str],
        report_type: str,
        title: str,
    ) -> str:
        """
        Generate a structured report from session content.

        Uses all chunks from the specified sessions (not similarity-filtered)
        to give the LLM a full picture for report writing.
        """
        logger.info("Generating '%s' report from %d sessions", report_type, len(session_ids))

        all_parts: list[str] = []
        for sid in session_ids:
            session = vector_store.get_session(sid)
            if not session:
                continue

            source_label = ", ".join(
                n.split("/")[-1].split("\\")[-1] for n in session.source_names
            )
            chunks = vector_store.get_all_chunks(sid)
            # Limit context to avoid overwhelming the LLM
            selected = chunks[:30]
            all_parts.append(f"=== Source: {source_label} ===")
            for chunk_text, _ in selected:
                all_parts.append(chunk_text)

        context = "\n\n".join(all_parts)

        report_text = await llm_service.generate_report(context, report_type, title)
        return report_text


# Module-level singleton
rag_service = RAGService()
