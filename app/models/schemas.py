"""
Pydantic request / response schemas for the API layer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ── Requests ──────────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    """Ask a question against a previously created session."""
    session_id: str = Field(..., description="Session ID returned by upload or scrape")
    question: str = Field(..., min_length=1, description="User question")


class ScrapeRequest(BaseModel):
    """Request to scrape a website and create a Q&A session."""
    url: str = Field(..., description="Full URL of the website to scrape")


class CompareRequest(BaseModel):
    """Compare content across multiple sessions."""
    session_ids: list[str] = Field(..., min_length=2, description="Two or more session IDs to compare")
    question: str = Field(..., min_length=1, description="Comparison question")


class ReportRequest(BaseModel):
    """Generate a report from one or more sessions."""
    session_ids: list[str] = Field(..., min_length=1, description="Session IDs to include")
    report_type: str = Field(
        default="summary",
        description="Report type: 'summary', 'analysis', or 'comparison'",
    )
    title: str = Field(default="RAG Report", description="Report title")


# ── Responses ─────────────────────────────────────────────────────────────

class SourceChunk(BaseModel):
    """A single retrieved context chunk."""
    text: str
    score: float = Field(..., description="Similarity score")
    source: str = Field(default="", description="Source name (filename or URL)")


class MemoryTurn(BaseModel):
    """A single Q&A turn from conversation memory."""
    question: str
    answer: str


class AnswerResponse(BaseModel):
    """LLM-generated answer along with source context."""
    session_id: str
    question: str
    answer: str
    sources: list[SourceChunk] = []
    memory_used: int = Field(default=0, description="Number of memory turns included")


class CompareResponse(BaseModel):
    """LLM-generated comparison across multiple sessions."""
    session_ids: list[str]
    question: str
    answer: str
    sources: list[SourceChunk] = []


class ReportResponse(BaseModel):
    """Generated report with optional PDF download."""
    session_ids: list[str]
    report_type: str
    title: str
    report_text: str
    pdf_download_url: str = Field(default="", description="URL to download PDF")


class UploadResponse(BaseModel):
    """Response after document upload."""
    session_id: str
    filenames: list[str]
    total_chunks: int
    message: str = "Documents processed successfully"


class ScrapeResponse(BaseModel):
    """Response after website scraping."""
    session_id: str
    url: str
    total_chunks: int
    message: str = "Website scraped successfully"


class SessionInfo(BaseModel):
    """Info about an active session."""
    session_id: str
    source_type: str = Field(..., description="'document' or 'website'")
    source_names: list[str]
    total_chunks: int
    created_at: datetime


class SessionListResponse(BaseModel):
    """List of all active sessions."""
    sessions: list[SessionInfo]


class HealthResponse(BaseModel):
    """Health-check response."""
    status: str = "healthy"
    embedding_model: str
    llm_model: str
    active_sessions: int
    gpu_available: bool = False


class ErrorResponse(BaseModel):
    """Standard error body."""
    detail: str
