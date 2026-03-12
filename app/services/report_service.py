"""
Report service — generates structured reports and exports to PDF.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Ensure reports directory exists
REPORTS_DIR = Path(settings.reports_dir)
REPORTS_DIR.mkdir(exist_ok=True)


class ReportPDF(FPDF):
    """Custom PDF with header/footer branding."""

    def __init__(self, title: str = "RAG Report") -> None:
        super().__init__()
        self._title = title
        self.set_auto_page_break(auto=True, margin=25)

    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, self._title, align="L")
        self.ln(4)
        self.set_draw_color(100, 102, 241)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(8)

    def footer(self):
        self.set_y(-20)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")


class ReportService:
    """Generates and exports PDF reports."""

    def export_pdf(self, report_text: str, title: str) -> str:
        """
        Render report text to a styled PDF file.

        Args:
            report_text: The LLM-generated report content.
            title: Report title for header.

        Returns:
            Filename of the generated PDF.
        """
        pdf = ReportPDF(title=title)
        pdf.alias_nb_pages()
        pdf.add_page()

        # Title block
        pdf.set_font("Helvetica", "B", 18)
        pdf.set_text_color(30, 30, 50)
        pdf.cell(0, 12, title, align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

        # Date
        now = datetime.now(timezone.utc).strftime("%B %d, %Y")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(120, 120, 120)
        pdf.cell(0, 8, f"Generated: {now}", align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(6)

        # Divider
        pdf.set_draw_color(200, 200, 200)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(8)

        # Render content
        self._render_markdown(pdf, report_text)

        # Save
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        safe_title = re.sub(r'[^\w\s-]', '', title).strip().replace(' ', '_')[:30]
        filename = f"{safe_title}_{timestamp}.pdf"
        filepath = REPORTS_DIR / filename
        pdf.output(str(filepath))

        logger.info("PDF report saved: %s", filepath)
        return filename

    @staticmethod
    def _render_markdown(pdf: FPDF, text: str) -> None:
        """Parse markdown-ish text and render with formatting."""
        lines = text.split("\n")

        for line in lines:
            stripped = line.strip()

            if not stripped:
                pdf.ln(4)
                continue

            # Headings
            if stripped.startswith("### "):
                pdf.set_font("Helvetica", "B", 12)
                pdf.set_text_color(60, 60, 80)
                pdf.multi_cell(0, 7, stripped[4:])
                pdf.ln(2)
            elif stripped.startswith("## "):
                pdf.set_font("Helvetica", "B", 14)
                pdf.set_text_color(40, 40, 60)
                pdf.multi_cell(0, 8, stripped[3:])
                pdf.ln(3)
            elif stripped.startswith("# "):
                pdf.set_font("Helvetica", "B", 16)
                pdf.set_text_color(30, 30, 50)
                pdf.multi_cell(0, 9, stripped[2:])
                pdf.ln(4)
            # Bullet points
            elif stripped.startswith("- ") or stripped.startswith("* "):
                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(50, 50, 50)
                pdf.cell(8)  # indent
                pdf.multi_cell(0, 6, f"\u2022  {stripped[2:]}")
                pdf.ln(1)
            # Numbered lists
            elif len(stripped) > 2 and stripped[0].isdigit() and stripped[1] in '.):':
                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(50, 50, 50)
                pdf.cell(5)  # indent
                pdf.multi_cell(0, 6, stripped)
                pdf.ln(1)
            # Bold lines (starting with **)
            elif stripped.startswith("**") and stripped.endswith("**"):
                pdf.set_font("Helvetica", "B", 11)
                pdf.set_text_color(40, 40, 60)
                pdf.multi_cell(0, 7, stripped.strip("*"))
                pdf.ln(2)
            # Normal paragraph
            else:
                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(50, 50, 50)
                pdf.multi_cell(0, 6, stripped)
                pdf.ln(2)


# Module-level singleton
report_service = ReportService()
