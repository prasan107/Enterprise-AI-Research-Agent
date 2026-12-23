
from unittest.mock import MagicMock

from backend.research import graph


def test_search_sources_success_and_deduplication(monkeypatch):
    ai_service = MagicMock()
    ai_service.generate_search_queries.return_value = [
        "AI healthcare",
        "healthcare automation",
        "ignored third query",
    ]

    provider = MagicMock()
    provider.search.side_effect = [
        [
            {"url": "https://example.com/a", "title": "Article A"},
            {"url": "https://example.com/b", "title": "Article B"},
        ],
        [
            {"url": "https://example.com/a", "title": "Duplicate A"},
            {"url": "https://example.com/c", "title": "Article C"},
        ],
    ]

    monkeypatch.setattr(graph, "AIService", lambda: ai_service)
    monkeypatch.setattr(graph, "get_search_provider", lambda: provider)

    result = graph.search_sources_node({
        "research_questions": [
            {"sub_question": "How is AI used in healthcare?"}
        ],
        "current_question_index": 0,
    })

    assert result["search_queries"] == [
        "AI healthcare",
        "healthcare automation",
    ]

    assert [
        source["url"] for source in result["discovered_sources"]
    ] == [
        "https://example.com/a",
        "https://example.com/b",
        "https://example.com/c",
    ]

    assert result["errors"] == []
    assert provider.search.call_count == 2


def test_search_sources_continues_after_one_query_fails(monkeypatch):
    ai_service = MagicMock()
    ai_service.generate_search_queries.return_value = [
        "query one",
        "query two",
    ]

    provider = MagicMock()
    provider.search.side_effect = [
        RuntimeError("Temporary failure 1"),
        RuntimeError("Temporary failure 2"),
        RuntimeError("Temporary failure 3"),
        [{"url": "https://example.com/success"}],
    ]

    monkeypatch.setattr(graph, "AIService", lambda: ai_service)
    monkeypatch.setattr(graph, "get_search_provider", lambda: provider)
    monkeypatch.setattr(graph.time, "sleep", MagicMock())

    result = graph.search_sources_node({
        "research_questions": [
            {"sub_question": "Research question"}
        ],
        "current_question_index": 0,
    })

    assert result["discovered_sources"] == [
        {"url": "https://example.com/success"}
    ]

    assert len(result["errors"]) == 1
    assert result["errors"][0]["node"] == "search_sources"
    assert "query one" in result["errors"][0]["message"]
    assert "Temporary failure 3" in result["errors"][0]["message"]

    assert provider.search.call_count == 4


def test_search_sources_invalid_question_index(monkeypatch):
    ai_service = MagicMock()

    monkeypatch.setattr(graph, "AIService", lambda: ai_service)

    result = graph.search_sources_node({
        "research_questions": [
            {"sub_question": "Research question"}
        ],
        "current_question_index": 1,
    })

    assert result["search_queries"] == []
    assert result["discovered_sources"] == []
    assert result["errors"][0]["node"] == "search_sources"
    assert "out of range" in result["errors"][0]["message"]

    ai_service.generate_search_queries.assert_not_called()


def test_search_sources_query_generation_failure(monkeypatch):
    ai_service = MagicMock()
    ai_service.generate_search_queries.side_effect = RuntimeError(
        "Query generation failed"
    )

    monkeypatch.setattr(graph, "AIService", lambda: ai_service)

    result = graph.search_sources_node({
        "research_questions": [
            {"sub_question": "Research question"}
        ],
        "current_question_index": 0,
    })

    assert result["search_queries"] == []
    assert result["discovered_sources"] == []
    assert result["errors"][0]["node"] == "search_sources"
    assert "Query generation failed" in result["errors"][0]["message"]


def test_search_sources_empty_results(monkeypatch):
    ai_service = MagicMock()
    ai_service.generate_search_queries.return_value = ["AI research"]

    provider = MagicMock()
    provider.search.return_value = []

    monkeypatch.setattr(graph, "AIService", lambda: ai_service)
    monkeypatch.setattr(graph, "get_search_provider", lambda: provider)

    result = graph.search_sources_node({
        "research_questions": [
            {"sub_question": "Research question"}
        ],
        "current_question_index": 0,
    })

    assert result["search_queries"] == ["AI research"]
    assert result["discovered_sources"] == []
    assert result["errors"] == []
