
from typing import List
from ddgs import DDGS


class WebSearchTool:
    """
    Free web search tool using DDGS.

    This tool searches the public web and returns a limited number
    of relevant results.
    """

    def __init__(
        self,
        max_results: int = 5,
        region: str = "in-en",
        timeout: int = 10,
    ):
        self.max_results = max_results
        self.region = region
        self.timeout = timeout

    def search(self, query: str) -> List[dict]:
        """
        Search the web and return normalized results.
        """

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        searcher = DDGS(timeout=self.timeout)

        results = searcher.text(
            query,
            region=self.region,
            safesearch="moderate",
            max_results=self.max_results,
        )

        normalized_results = []

        for result in results:
            normalized_results.append(
                {
                    "title": result.get("title", ""),
                    "url": result.get("href", ""),
                    "snippet": result.get("body", ""),
                }
            )

        return normalized_results
