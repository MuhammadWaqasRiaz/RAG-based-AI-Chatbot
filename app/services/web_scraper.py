"""
Web scraper — fetches and cleans visible text from a webpage.
"""

from __future__ import annotations

import httpx
from bs4 import BeautifulSoup

from app.core.logging import get_logger

logger = get_logger(__name__)

# Elements that carry no useful textual content
_STRIP_TAGS = {
    "script", "style", "nav", "footer", "header",
    "noscript", "iframe", "svg", "img", "form",
    "button", "input", "select", "textarea",
}


class WebScraper:
    """Async website text extractor."""

    _TIMEOUT = 30.0  # seconds
    _HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
    }

    async def scrape(self, url: str) -> str:
        """
        Fetch a URL and return cleaned visible text.

        Args:
            url: Full URL to scrape.

        Returns:
            Cleaned text content.

        Raises:
            httpx.HTTPStatusError: On non-2xx responses.
        """
        logger.info("Scraping URL: %s", url)

        async with httpx.AsyncClient(
            timeout=self._TIMEOUT,
            headers=self._HEADERS,
            follow_redirects=True,
        ) as client:
            response = await client.get(url)
            response.raise_for_status()

        text = self._parse_html(response.text)
        logger.info("Extracted %d characters from '%s'", len(text), url)
        return text

    # ── Internal ──────────────────────────────────────────────────────────

    @staticmethod
    def _parse_html(html: str) -> str:
        soup = BeautifulSoup(html, "lxml")

        # Remove noisy elements
        for tag in soup.find_all(_STRIP_TAGS):
            tag.decompose()

        # Get visible text, collapse whitespace
        lines: list[str] = []
        for line in soup.get_text(separator="\n").splitlines():
            cleaned = line.strip()
            if cleaned:
                lines.append(cleaned)

        return "\n".join(lines)


# Module-level singleton
web_scraper = WebScraper()
