
from types import SimpleNamespace
from unittest.mock import MagicMock

from backend.research import graph
from backend.db import database, repositories


def test_plan_research_success(monkeypatch):
    ai_service = MagicMock()
    ai_service.plan_research.return_value = {
        "sub_questions": [
            {
                "sub_question": "What are the main challenges?",
                "dimension": "technical",
            },
            {
                "sub_question": "What are the costs?",
                "dimension": "financial",
            },
        ]
    }

    db = MagicMock()

    monkeypatch.setattr(
        graph,
        "AIService",
        lambda: ai_service,
    )
    monkeypatch.setattr(
        database,
        "SessionLocal",
        lambda: db,
    )

    created_questions = []

    def fake_create_question(
        db,
        session_id,
        sub_question,
        dimension,
    ):
        question = SimpleNamespace(
            id=len(created_questions) + 1,
            sub_question=sub_question,
            dimension=dimension,
        )
        created_questions.append(question)
        return question

    monkeypatch.setattr(
        repositories,
        "create_research_question",
        fake_create_question,
    )

    result = graph.plan_research_node({
        "original_question": "Research AI adoption",
        "session_id": 10,
    })

    assert len(result["research_questions"]) == 2
    assert result["current_question_index"] == 0

    assert result["research_questions"][0] == {
        "id": 1,
        "sub_question": "What are the main challenges?",
        "dimension": "technical",
    }

    assert result["research_questions"][1] == {
        "id": 2,
        "sub_question": "What are the costs?",
        "dimension": "financial",
    }

    ai_service.plan_research.assert_called_once_with(
        "Research AI adoption"
    )

    db.close.assert_called_once()


def test_plan_research_missing_session_id(monkeypatch):
    ai_service = MagicMock()
    ai_service.plan_research.return_value = {
        "sub_questions": [
            {
                "sub_question": "Question A",
                "dimension": "technical",
            }
        ]
    }

    db = MagicMock()

    monkeypatch.setattr(
        graph,
        "AIService",
        lambda: ai_service,
    )
    monkeypatch.setattr(
        database,
        "SessionLocal",
        lambda: db,
    )

    result = graph.plan_research_node({
        "original_question": "Research AI adoption",
    })

    assert "errors" in result
    assert result["errors"][0]["node"] == "plan_research"
    assert "session_id is required" in result["errors"][0]["message"]

    db.close.assert_called_once()


def test_plan_research_ai_failure(monkeypatch):
    ai_service = MagicMock()
    ai_service.plan_research.side_effect = RuntimeError(
        "AI planning unavailable"
    )

    session_local = MagicMock()

    monkeypatch.setattr(
        graph,
        "AIService",
        lambda: ai_service,
    )
    monkeypatch.setattr(
        database,
        "SessionLocal",
        session_local,
    )

    result = graph.plan_research_node({
        "original_question": "Research AI adoption",
        "session_id": 10,
    })

    assert result["errors"][0]["node"] == "plan_research"
    assert "AI planning unavailable" in result["errors"][0]["message"]

    session_local.assert_not_called()


def test_plan_research_database_failure(monkeypatch):
    ai_service = MagicMock()
    ai_service.plan_research.return_value = {
        "sub_questions": [
            {
                "sub_question": "Question A",
                "dimension": "technical",
            }
        ]
    }

    db = MagicMock()

    monkeypatch.setattr(
        graph,
        "AIService",
        lambda: ai_service,
    )
    monkeypatch.setattr(
        database,
        "SessionLocal",
        lambda: db,
    )

    monkeypatch.setattr(
        repositories,
        "create_research_question",
        MagicMock(
            side_effect=RuntimeError("Database insert failed")
        ),
    )

    result = graph.plan_research_node({
        "original_question": "Research AI adoption",
        "session_id": 10,
    })

    assert result["errors"][0]["node"] == "plan_research"
    assert "Database insert failed" in result["errors"][0]["message"]

    db.close.assert_called_once()
