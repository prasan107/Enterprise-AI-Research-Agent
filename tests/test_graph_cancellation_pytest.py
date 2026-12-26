
import threading
import time

import pytest

from backend.research.cancellation import ResearchCancelled
from backend.research import graph as research_graph


def test_node_raises_when_session_is_already_cancelled():
    event = threading.Event()
    event.set()

    state = {
        "session_id": 1,
        "original_question": "Test question",
        "cancellation_event": event,
    }

    with pytest.raises(ResearchCancelled):
        research_graph.plan_research_node(state)


def test_search_retry_wait_is_interrupted_by_cancellation(monkeypatch):
    event = threading.Event()

    class FailingProvider:
        def search(self, query, max_results):
            event.set()
            raise RuntimeError("Temporary search failure")

    with pytest.raises(ResearchCancelled):
        research_graph._search_with_retry(
            FailingProvider(),
            query="test query",
            cancellation_event=event,
        )


def test_comparison_retry_wait_is_interrupted_by_cancellation():
    event = threading.Event()

    class FailingAIService:
        def compare_findings(
            self,
            claim_a,
            claim_b,
            cancellation_event=None,
        ):
            event.set()
            raise RuntimeError("Temporary comparison failure")

    with pytest.raises(ResearchCancelled):
        research_graph._compare_with_retry(
            FailingAIService(),
            "Claim A",
            "Claim B",
            cancellation_event=event,
        )


def test_check_existing_knowledge_stops_when_cancelled_during_loop(
    monkeypatch,
):
    event = threading.Event()

    class FakeChroma:
        def search_similar_findings(
            self,
            query_text,
            n_results,
            similarity_threshold,
        ):
            return [
                {
                    "dimension": "test",
                    "source_id": 1,
                    "claim": "Finding one",
                    "similarity": 0.9,
                }
            ]

    monkeypatch.setattr(
        research_graph,
        "get_chroma_service",
        lambda: FakeChroma(),
    )

    state = {
        "research_questions": [
            {
                "id": 1,
                "sub_question": "Test question",
                "dimension": "test",
            }
        ],
        "current_question_index": 0,
        "cancellation_event": event,
    }

    original_check = research_graph._check_cancelled
    check_count = {"value": 0}

    def cancel_during_processing(current_state):
        check_count["value"] += 1

        if check_count["value"] == 4:
            event.set()

        original_check(current_state)

    monkeypatch.setattr(
        research_graph,
        "_check_cancelled",
        cancel_during_processing,
    )

    with pytest.raises(ResearchCancelled):
        research_graph.check_existing_knowledge_node(state)
