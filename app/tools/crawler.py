
import requests
from bs4 import BeautifulSoup


class WebCrawler:
    """
    Simple web page crawler.

    Downloads a webpage and extracts readable text.
    """

    def __init__(
        self,
        timeout: int = 10,
        max_chars: int = 15000,
    ):
        self.timeout = timeout
        self.max_chars = max_chars

    def fetch(self, url: str) -> dict:
        """
        Fetch a webpage and extract its text content.
        """

        if not url or not url.strip():
            raise ValueError("URL cannot be empty.")

        headers = {
            "User-Agent": (
                "Mozilla/5.0 "
                "(compatible; MultiAgentResearchAssistant/1.0)"
            )
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=self.timeout,
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # Remove elements that usually don't contain
        # useful article content.
        for element in soup(
            ["script", "style", "noscript", "nav", "footer"]
        ):
            element.decompose()

        text = soup.get_text(
            separator=" ",
            strip=True
        )

        # Limit the amount of content passed downstream.
        text = text[:self.max_chars]

        title = ""

        if soup.title:
            title = soup.title.get_text(
                strip=True
            )

        return {
            "url": url,
            "title": title,
            "content": text,
        }
