"""
Search provider abstraction.

The research agent talks to SearchProvider, not directly to Tavily.
This keeps the search dependency replaceable if Tavily becomes
unavailable, changes pricing, or needs to be replaced later.
"""

import os
from abc import ABC, abstractmethod

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


class SearchProvider(ABC):
    """Interface that every search provider must implement."""

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> list[dict]:
        """
        Search the web and return normalized results.

        Each result should contain:
        - title
        - url
        - content
        - snippet
        - published_date
        """
        raise NotImplementedError


class TavilySearchProvider(SearchProvider):
    """Tavily implementation of the SearchProvider interface."""

    def __init__(
        self,
        api_key: str | None = None,
        search_depth: str = "basic",
    ):
        api_key = api_key or os.getenv("TAVILY_API_KEY")

        if not api_key:
            raise ValueError(
                "TAVILY_API_KEY is not configured. "
                "Add it to your .env file."
            )

        self.client = TavilyClient(api_key=api_key)
        self.search_depth = search_depth

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        """Run a Tavily search and normalize the response."""

        response = self.client.search(
            query=query,
            max_results=max_results,
            search_depth=self.search_depth,
            include_raw_content="markdown",
        )

        results = []

        for item in response.get("results", []):
            # Tavily's raw_content contains the extracted page content.
            # Fall back to the normal search content if extraction fails.
            full_content = (
                item.get("raw_content")
                or item.get("content", "")
            )

            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": full_content,
                    "snippet": item.get("content", ""),
                    "published_date": item.get("published_date"),
                }
            )

        return results


_search_provider: SearchProvider | None = None


def get_search_provider() -> SearchProvider:
    """
    Return the shared search provider instance.

    LangGraph nodes use this function instead of constructing
    Tavily clients themselves.
    """
    global _search_provider

    if _search_provider is None:
        _search_provider = TavilySearchProvider()

    return _search_provider