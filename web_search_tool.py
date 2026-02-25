from __future__ import annotations

from langchain_tavily import TavilySearchResults


def get_web_search_tool():
    """
    Return a Tavily-based web search tool for general knowledge queries.

    This uses the TAVILY_API_KEY environment variable.
    """
    # Configure some sensible defaults:
    return TavilySearchResults(
        max_results=5,
        search_depth="basic",
        include_answer=True,
        include_raw_content=False,
    )

