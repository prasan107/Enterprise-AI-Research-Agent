import pytest
from unittest.mock import MagicMock, call

from backend.research import graph


# --------------------------------------------------
# SEARCH RETRY TESTS
# --------------------------------------------------

def test_search_retry_succeeds_immediately(monkeypatch):
    provider = MagicMock()
    provider.search.return_value = [{"url": "https://example.com"}]

    sleep_mock = MagicMock()
    monkeypatch.setattr(graph.time, "sleep", sleep_mock)

    result = graph._search_with_retry(provider, "AI research")

    assert result == [{"url": "https://example.com"}]
    provider.search.assert_called_once_with(
        query="AI research",
        max_results=3,
    )
    sleep_mock.assert_not_called()


def test_search_retry_succeeds_after_failure(monkeypatch):
    provider = MagicMock()
    provider.search.side_effect = [
        RuntimeError("Temporary failure"),
        [{"url": "https://example.com"}],
    ]

    sleep_mock = MagicMock()
    monkeypatch.setattr(graph.time, "sleep", sleep_mock)

    result = graph._search_with_retry(provider, "AI research")

    assert result == [{"url": "https://example.com"}]
    assert provider.search.call_count == 2
    sleep_mock.assert_called_once_with(
        graph.RETRY_BASE_DELAY_SECONDS
    )


def test_search_retry_raises_after_all_attempts(monkeypatch):
    provider = MagicMock()
    provider.search.side_effect = RuntimeError("Search unavailable")

    sleep_mock = MagicMock()
    monkeypatch.setattr(graph.time, "sleep", sleep_mock)

    with pytest.raises(RuntimeError, match="Search unavailable"):
        graph._search_with_retry(provider, "AI research")

    assert provider.search.call_count == graph.MAX_SEARCH_RETRIES

    expected_delays = [
        graph.RETRY_BASE_DELAY_SECONDS * (2 ** attempt)
        for attempt in range(graph.MAX_SEARCH_RETRIES - 1)
    ]

    assert sleep_mock.call_args_list == [
        call(delay) for delay in expected_delays
    ]


# --------------------------------------------------
# COMPARISON RETRY TESTS
# --------------------------------------------------

def test_comparison_retry_succeeds_immediately(monkeypatch):
    ai_service = MagicMock()
    ai_service.compare_findings.return_value = {
        "relationship": "supports",
        "explanation": "Claims agree.",
    }

    sleep_mock = MagicMock()
    monkeypatch.setattr(graph.time, "sleep", sleep_mock)

    result = graph._compare_with_retry(
        ai_service,
        "Claim A",
        "Claim B",
    )

    assert result["relationship"] == "supports"

    ai_service.compare_findings.assert_called_once_with(
        "Claim A",
        "Claim B",
    )

    sleep_mock.assert_not_called()


def test_comparison_retry_succeeds_after_failure(monkeypatch):
    ai_service = MagicMock()
    ai_service.compare_findings.side_effect = [
        RuntimeError("Temporary timeout"),
        {
            "relationship": "contradicts",
            "explanation": "Claims disagree.",
        },
    ]

    sleep_mock = MagicMock()
    monkeypatch.setattr(graph.time, "sleep", sleep_mock)

    result = graph._compare_with_retry(
        ai_service,
        "Claim A",
        "Claim B",
    )

    assert result["relationship"] == "contradicts"
    assert ai_service.compare_findings.call_count == 2

    sleep_mock.assert_called_once_with(
        graph.RETRY_BASE_DELAY_SECONDS
    )


def test_comparison_retry_raises_after_all_attempts(monkeypatch):
    ai_service = MagicMock()
    ai_service.compare_findings.side_effect = RuntimeError(
        "Comparison unavailable"
    )

    sleep_mock = MagicMock()
    monkeypatch.setattr(graph.time, "sleep", sleep_mock)

    with pytest.raises(
        RuntimeError,
        match="Comparison unavailable",
    ):
        graph._compare_with_retry(
            ai_service,
            "Claim A",
            "Claim B",
        )

    assert (
        ai_service.compare_findings.call_count
        == graph.MAX_COMPARISON_RETRIES
    )

    expected_delays = [
        graph.RETRY_BASE_DELAY_SECONDS * (2 ** attempt)
        for attempt in range(graph.MAX_COMPARISON_RETRIES - 1)
    ]

    assert sleep_mock.call_args_list == [
        call(delay) for delay in expected_delays
    ]


# --------------------------------------------------
# QUESTION PROGRESSION TESTS
# --------------------------------------------------

def test_advance_to_next_question_increments_index():
    result = graph.advance_to_next_question_node({
        "current_question_index": 0,
    })

    assert result == {
        "current_question_index": 1,
    }


def test_advance_to_next_question_defaults_to_zero():
    result = graph.advance_to_next_question_node({})

    assert result == {
        "current_question_index": 1,
    }


def test_has_more_questions_returns_advance():
    state = {
        "current_question_index": 0,
        "research_questions": [
            {"id": 1},
            {"id": 2},
        ],
    }

    assert graph.has_more_questions(state) == (
        "advance_to_next_question"
    )


def test_has_more_questions_returns_end():
    state = {
        "current_question_index": 1,
        "research_questions": [
            {"id": 1},
            {"id": 2},
        ],
    }

    assert graph.has_more_questions(state) == "end"


def test_has_more_questions_returns_end_for_empty_questions():
    state = {
        "current_question_index": 0,
        "research_questions": [],
    }

    assert graph.has_more_questions(state) == "end"


# --------------------------------------------------
# KNOWLEDGE CHECK ROUTING TESTS
# --------------------------------------------------

def test_knowledge_check_routes_to_reuse():
    state = {
        "coverage_sufficient": True,
    }

    assert graph.route_after_knowledge_check(state) == (
        "reuse_existing_findings"
    )


def test_knowledge_check_routes_to_search():
    state = {
        "coverage_sufficient": False,
    }

    assert graph.route_after_knowledge_check(state) == (
        "search_sources"
    )


def test_knowledge_check_defaults_to_search():
    assert graph.route_after_knowledge_check({}) == "search_sources"


# --------------------------------------------------
# PRODUCTION GRAPH COMPILATION TEST
# --------------------------------------------------

def test_production_research_graph_compiles():
    compiled_graph = graph.build_research_graph()

    assert compiled_graph is not None

    actual_nodes = set(compiled_graph.get_graph().nodes.keys())

    expected_nodes = {
        "plan_research",
        "check_existing_knowledge",
        "reuse_existing_findings",
        "search_sources",
        "collect_sources",
        "extract_findings",
        "compare_findings",
        "detect_contradictions",
        "generate_conclusion",
        "advance_to_next_question",
    }

    assert expected_nodes.issubset(actual_nodes)