"""
LLM service — async wrapper around the Ollama Python client.

Provides specialized prompts for Q&A, comparison, and report generation.
"""

from __future__ import annotations

import ollama as _ollama_pkg

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# ── Prompt Templates ──────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are an expert AI assistant with deep knowledge in documents, websites, "
    "and digital marketing. Use the provided context to answer the user question "
    "in a **detailed, structured, and actionable manner**.\n\n"
    "Guidelines:\n"
    "- Combine information from all context chunks and synthesize them coherently.\n"
    "- Provide examples or steps where relevant, and explain reasoning clearly.\n"
    "- Do NOT invent information — only use the provided context.\n"
    "- Answer in a clear, detailed, step-by-step format.\n"
    "- Use headings or numbered lists if it helps clarity.\n"
    "- If multiple points are mentioned in context, summarize and combine them coherently.\n"
    "- If the context does not contain enough information, say so clearly.\n"
)

_COMPARISON_PROMPT = (
    "You are an expert analyst. You are given context from MULTIPLE sources. "
    "Your job is to **compare, contrast, and analyze** the content across sources.\n\n"
    "Guidelines:\n"
    "- Clearly identify which information comes from which source.\n"
    "- Highlight similarities and differences.\n"
    "- Provide a structured comparison using headings, tables, or numbered lists.\n"
    "- Synthesize findings into actionable insights.\n"
    "- Do NOT invent information — only use the provided context.\n"
)

_REPORT_PROMPTS = {
    "summary": (
        "You are a professional report writer. Generate a comprehensive SUMMARY report "
        "based on the provided content. Structure the report with:\n"
        "- An executive summary\n"
        "- Key findings organized by topic\n"
        "- Detailed analysis of important points\n"
        "- A conclusion\n"
        "Use headings (## and ###), bullet points, and numbered lists for clarity.\n"
    ),
    "analysis": (
        "You are a professional analyst. Generate a detailed ANALYSIS report "
        "based on the provided content. Structure the report with:\n"
        "- Overview and objectives\n"
        "- Detailed analysis of each component or topic\n"
        "- Strengths and weaknesses identified\n"
        "- Recommendations and actionable insights\n"
        "- Conclusion\n"
        "Use headings (## and ###), bullet points, and numbered lists for clarity.\n"
    ),
    "comparison": (
        "You are a professional analyst. Generate a detailed COMPARISON report "
        "between the provided sources. Structure the report with:\n"
        "- Overview of sources being compared\n"
        "- Side-by-side comparison of key aspects\n"
        "- Similarities and differences\n"
        "- Strengths of each source\n"
        "- Recommendations\n"
        "- Conclusion\n"
        "Use headings (## and ###), bullet points, and numbered lists for clarity.\n"
    ),
}


class LLMService:
    """Talks to a locally-running Ollama instance."""

    def __init__(self) -> None:
        self._client = _ollama_pkg.AsyncClient(host=settings.ollama_base_url)

    # ── Standard Q&A ──────────────────────────────────────────────────────

    async def generate(
        self,
        context: str,
        question: str,
        memory: str = "",
    ) -> str:
        """Send context + question (+ optional memory) to LLM."""
        parts: list[str] = []
        if memory:
            parts.append(f"{memory}\n\n")
        parts.append(f"Context:\n---\n{context}\n---\n\n")
        parts.append(f"Question: {question}\n\nAnswer:")

        user_message = "".join(parts)

        logger.info(
            "Calling Ollama model '%s' (context: %d chars, memory: %d chars)",
            settings.ollama_model, len(context), len(memory),
        )

        response = await self._client.chat(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )

        answer: str = response["message"]["content"]
        logger.info("LLM response received (%d chars).", len(answer))
        return answer

    # ── Comparison ────────────────────────────────────────────────────────

    async def generate_comparison(
        self,
        contexts_by_source: dict[str, str],
        question: str,
    ) -> str:
        """Generate a comparison answer across multiple sources."""
        context_parts: list[str] = []
        for source_name, context in contexts_by_source.items():
            context_parts.append(f"=== Source: {source_name} ===\n{context}")

        user_message = (
            f"Content from multiple sources:\n---\n"
            f"\n\n".join(context_parts)
            + f"\n---\n\nQuestion: {question}\n\nComparison and Analysis:"
        )

        logger.info("Calling Ollama for comparison (%d sources)", len(contexts_by_source))

        response = await self._client.chat(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": _COMPARISON_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )

        return response["message"]["content"]

    # ── Report Generation ─────────────────────────────────────────────────

    async def generate_report(
        self,
        context: str,
        report_type: str,
        title: str,
    ) -> str:
        """Generate a structured report."""
        system = _REPORT_PROMPTS.get(report_type, _REPORT_PROMPTS["summary"])

        user_message = (
            f"Report Title: {title}\n\n"
            f"Content to analyze:\n---\n{context}\n---\n\n"
            f"Generate a professional {report_type} report:"
        )

        logger.info("Generating '%s' report (title: %s)", report_type, title)

        response = await self._client.chat(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        )

        return response["message"]["content"]

    # ── Health ────────────────────────────────────────────────────────────

    async def health_check(self) -> bool:
        try:
            models = await self._client.list()
            available = [m.model for m in models.models]
            return any(settings.ollama_model in name for name in available)
        except Exception:
            return False


# Module-level singleton
llm_service = LLMService()
