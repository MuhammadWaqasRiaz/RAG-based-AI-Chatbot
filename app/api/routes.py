"""
API routes — all FastAPI endpoints for the RAG chatbot.
"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from app.core.config import settings
from app.core.logging import get_logger
from app.models.schemas import (
    AnswerResponse,
    CompareRequest,
    CompareResponse,
    ErrorResponse,
    HealthResponse,
    QuestionRequest,
    ReportRequest,
    ReportResponse,
    ScrapeRequest,
    ScrapeResponse,
    SessionInfo,
    SessionListResponse,
    UploadResponse,
)
from app.services.chunker import text_chunker
from app.services.document_loader import document_loader
from app.services.embedding_service import embedding_service
from app.services.llm_service import llm_service
from app.services.rag_service import rag_service
from app.services.report_service import report_service, REPORTS_DIR
from app.services.vector_store import vector_store
from app.services.web_scraper import web_scraper

logger = get_logger(__name__)
router = APIRouter(prefix="/api", tags=["RAG Chatbot"])


# ── Health ────────────────────────────────────────────────────────────────


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health_check():
    """Return service health information."""
    return HealthResponse(
        status="healthy",
        embedding_model=settings.embedding_model,
        llm_model=settings.ollama_model,
        active_sessions=vector_store.session_count,
        gpu_available=embedding_service.gpu_available,
    )


# ── Document Upload ──────────────────────────────────────────────────────


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload documents and create a Q&A session",
    responses={400: {"model": ErrorResponse}},
)
async def upload_documents(files: list[UploadFile] = File(...)):
    """
    Upload one or more documents (PDF, DOCX, TXT).
    A new session is created with a FAISS index built from the document content.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    all_chunks: list[str] = []
    filenames: list[str] = []

    for upload in files:
        filename = upload.filename or "unknown"
        try:
            content = await upload.read()
            text = await document_loader.load(filename, content)
            chunks = text_chunker.chunk(text)
            all_chunks.extend(chunks)
            filenames.append(filename)
            logger.info("Processed '%s' → %d chunks", filename, len(chunks))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Failed to process '%s'", filename)
            raise HTTPException(status_code=500, detail=f"Error processing '{filename}': {exc}")

    if not all_chunks:
        raise HTTPException(status_code=400, detail="No text could be extracted from the uploaded files.")

    embeddings = embedding_service.encode(all_chunks)
    session_id = vector_store.create_session(
        source_type="document",
        source_names=filenames,
        chunks=all_chunks,
        embeddings=embeddings,
    )

    return UploadResponse(
        session_id=session_id,
        filenames=filenames,
        total_chunks=len(all_chunks),
    )


# ── Website Scrape ────────────────────────────────────────────────────────


@router.post(
    "/websites/scrape",
    response_model=ScrapeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Scrape a website and create a Q&A session",
    responses={400: {"model": ErrorResponse}},
)
async def scrape_website(body: ScrapeRequest):
    """Scrape visible text from the given URL, chunk it, and build a FAISS index."""
    try:
        text = await web_scraper.scrape(body.url)
    except Exception as exc:
        logger.exception("Scraping failed for '%s'", body.url)
        raise HTTPException(status_code=400, detail=f"Failed to scrape URL: {exc}")

    if not text.strip():
        raise HTTPException(status_code=400, detail="No textual content could be extracted from the URL.")

    chunks = text_chunker.chunk(text)
    embeddings = embedding_service.encode(chunks)
    session_id = vector_store.create_session(
        source_type="website",
        source_names=[body.url],
        chunks=chunks,
        embeddings=embeddings,
    )

    return ScrapeResponse(
        session_id=session_id,
        url=body.url,
        total_chunks=len(chunks),
    )


# ── Ask Question (with memory) ───────────────────────────────────────────


@router.post(
    "/ask",
    response_model=AnswerResponse,
    summary="Ask a question about a session's content",
    responses={404: {"model": ErrorResponse}},
)
async def ask_question(body: QuestionRequest):
    """
    Ask a question against a session. Includes conversation memory for
    multi-turn Q&A.
    """
    try:
        answer = await rag_service.ask(session_id=body.session_id, question=body.question)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Session '{body.session_id}' not found.")
    except Exception as exc:
        logger.exception("Error answering question")
        raise HTTPException(status_code=500, detail=f"Error generating answer: {exc}")

    return answer


# ── Compare (multi-session) ──────────────────────────────────────────────


@router.post(
    "/compare",
    response_model=CompareResponse,
    summary="Compare content across multiple sessions",
    responses={400: {"model": ErrorResponse}},
)
async def compare_sessions(body: CompareRequest):
    """
    Compare content from two or more sessions. Useful for multi-document
    comparison or competitor website analysis.
    """
    try:
        result = await rag_service.compare(session_ids=body.session_ids, question=body.question)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.exception("Error during comparison")
        raise HTTPException(status_code=500, detail=f"Comparison error: {exc}")

    return result


# ── Report Generation ─────────────────────────────────────────────────────


@router.post(
    "/reports/generate",
    response_model=ReportResponse,
    summary="Generate a structured report with PDF export",
    responses={400: {"model": ErrorResponse}},
)
async def generate_report(body: ReportRequest):
    """
    Generate a professional report from session content.
    Returns the report text and a URL to download the PDF.
    """
    try:
        report_text = await rag_service.generate_report(
            session_ids=body.session_ids,
            report_type=body.report_type,
            title=body.title,
        )

        # Export to PDF
        pdf_filename = report_service.export_pdf(report_text, body.title)
        pdf_url = f"/api/reports/download/{pdf_filename}"

    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.exception("Error generating report")
        raise HTTPException(status_code=500, detail=f"Report error: {exc}")

    return ReportResponse(
        session_ids=body.session_ids,
        report_type=body.report_type,
        title=body.title,
        report_text=report_text,
        pdf_download_url=pdf_url,
    )


@router.get(
    "/reports/download/{filename}",
    summary="Download a generated PDF report",
    response_class=FileResponse,
)
async def download_report(filename: str):
    """Download a previously generated PDF report."""
    filepath = REPORTS_DIR / filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(
        path=str(filepath),
        media_type="application/pdf",
        filename=filename,
    )


# ── Sessions ──────────────────────────────────────────────────────────────


@router.get("/sessions", response_model=SessionListResponse, summary="List all active sessions")
async def list_sessions():
    """Return metadata for all active Q&A sessions."""
    sessions = vector_store.list_sessions()
    return SessionListResponse(
        sessions=[
            SessionInfo(
                session_id=s.session_id,
                source_type=s.source_type,
                source_names=s.source_names,
                total_chunks=len(s.chunks),
                created_at=s.created_at,
            )
            for s in sessions
        ]
    )


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a session",
)
async def delete_session(session_id: str):
    """Remove a session and free its FAISS index."""
    if not vector_store.delete_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
