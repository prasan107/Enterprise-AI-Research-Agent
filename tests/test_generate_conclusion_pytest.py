
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.research import graph


# 1. Successful conclusion generation and storage

@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.repositories.get_relationships_for_findings")
@patch("backend.db.repositories.create_conclusion")
def test_valid_conclusion_is_saved_and_returned(
    mock_create_conclusion,
    mock_get_relationships,
    mock_get_findings,
    mock_ai_service,
    mock_session,
):
    db = MagicMock()
    mock_session.return_value = db

    findings = [
        SimpleNamespace(
            id=101,
            claim="Demand increased by 20%.",
            category="Demand",
            confidence="High",
            source_id=10,
        ),
        SimpleNamespace(
            id=102,
            claim="Supply remained stable.",
            category="Supply",
            confidence="Medium",
            source_id=20,
        ),
    ]

    relationships = [
        SimpleNamespace(
            finding_a_id=101,
            finding_b_id=102,
            relationship_type="contradicts",
            explanation="The findings report conflicting trends.",
        )
    ]

    mock_get_findings.return_value = findings
    mock_get_relationships.return_value = relationships

    mock_ai_service.return_value.generate_conclusion.return_value = (
        "  Demand increased while supply remained stable.  "
    )

    mock_create_conclusion.return_value = SimpleNamespace(
        id=501,
        summary="Demand increased while supply remained stable.",
        contradictions_flagged=True,
    )

    result = graph.generate_conclusion_node({
        "research_questions": [{"id": 1}],
        "current_question_index": 0,
        "session_id": 55,
        "errors": [],
    })

    mock_get_findings.assert_called_once_with(db, 1)
    mock_get_relationships.assert_called_once_with(db, [101, 102])

    mock_ai_service.return_value.generate_conclusion.assert_called_once()

    mock_create_conclusion.assert_called_once_with(
        db,
        session_id=55,
        research_question_id=1,
        summary="Demand increased while supply remained stable.",
        contradictions_flagged=True,
        finding_ids=[101, 102],
    )

    assert result["conclusions"] == [
        {
            "id": 501,
            "research_question_id": 1,
            "summary": "Demand increased while supply remained stable.",
            "contradictions_flagged": True,
            "finding_ids": [101, 102],
        }
    ]

    assert result["errors"] == []
    db.close.assert_called_once()


# 2. No findings: skip conclusion generation

@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.get_findings_for_question")
def test_no_findings_skips_conclusion_generation(
    mock_get_findings,
    mock_ai_service,
    mock_session,
):
    db = MagicMock()
    mock_session.return_value = db
    mock_get_findings.return_value = []

    result = graph.generate_conclusion_node({
        "research_questions": [{"id": 1}],
        "current_question_index": 0,
        "session_id": 55,
        "errors": [],
    })

    assert result["conclusions"] == []
    assert len(result["errors"]) == 1
    assert result["errors"][0]["node"] == "generate_conclusion"
    assert "No findings" in result["errors"][0]["message"]

    mock_ai_service.return_value.generate_conclusion.assert_not_called()
    db.close.assert_called_once()


# 3. LLM failure: do not save a conclusion

@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.repositories.get_relationships_for_findings")
@patch("backend.db.repositories.create_conclusion")
def test_llm_failure_does_not_save_conclusion(
    mock_create_conclusion,
    mock_get_relationships,
    mock_get_findings,
    mock_ai_service,
    mock_session,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_findings.return_value = [
        SimpleNamespace(
            id=101,
            claim="Demand increased.",
            category="Demand",
            confidence="High",
            source_id=10,
        )
    ]
    mock_get_relationships.return_value = []

    mock_ai_service.return_value.generate_conclusion.side_effect = (
        Exception("Groq API unavailable")
    )

    result = graph.generate_conclusion_node({
        "research_questions": [{"id": 1}],
        "current_question_index": 0,
        "session_id": 55,
        "errors": [],
    })

    assert result["conclusions"] == []
    assert any(
        "LLM conclusion generation failed" in error["message"]
        for error in result["errors"]
    )

    mock_create_conclusion.assert_not_called()
    db.close.assert_called_once()


# 4. Empty AI response: do not save a conclusion

@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.repositories.get_relationships_for_findings")
@patch("backend.db.repositories.create_conclusion")
def test_empty_ai_response_does_not_save_conclusion(
    mock_create_conclusion,
    mock_get_relationships,
    mock_get_findings,
    mock_ai_service,
    mock_session,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_findings.return_value = [
        SimpleNamespace(
            id=101,
            claim="Demand increased.",
            category="Demand",
            confidence="High",
            source_id=10,
        )
    ]
    mock_get_relationships.return_value = []

    mock_ai_service.return_value.generate_conclusion.return_value = "   "

    result = graph.generate_conclusion_node({
        "research_questions": [{"id": 1}],
        "current_question_index": 0,
        "session_id": 55,
        "errors": [],
    })

    assert result["conclusions"] == []
    assert any(
        "empty conclusion" in error["message"]
        for error in result["errors"]
    )

    mock_create_conclusion.assert_not_called()
    db.close.assert_called_once()


# 5. Non-contradictory relationships: contradiction flag must be False

@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.repositories.get_relationships_for_findings")
@patch("backend.db.repositories.create_conclusion")
def test_non_contradictory_relationships_are_not_flagged(
    mock_create_conclusion,
    mock_get_relationships,
    mock_get_findings,
    mock_ai_service,
    mock_session,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_findings.return_value = [
        SimpleNamespace(
            id=101,
            claim="Demand increased.",
            category="Demand",
            confidence="High",
            source_id=10,
        ),
        SimpleNamespace(
            id=102,
            claim="Supply improved.",
            category="Supply",
            confidence="Medium",
            source_id=20,
        ),
    ]

    mock_get_relationships.return_value = [
        SimpleNamespace(
            finding_a_id=101,
            finding_b_id=102,
            relationship_type="supports",
            explanation="Both findings indicate improvement.",
        )
    ]

    mock_ai_service.return_value.generate_conclusion.return_value = (
        "Demand and supply both improved."
    )

    mock_create_conclusion.return_value = SimpleNamespace(
        id=502,
        summary="Demand and supply both improved.",
        contradictions_flagged=False,
    )

    result = graph.generate_conclusion_node({
        "research_questions": [{"id": 1}],
        "current_question_index": 0,
        "session_id": 55,
        "errors": [],
    })

    mock_create_conclusion.assert_called_once_with(
        db,
        session_id=55,
        research_question_id=1,
        summary="Demand and supply both improved.",
        contradictions_flagged=False,
        finding_ids=[101, 102],
    )

    assert result["conclusions"][0]["contradictions_flagged"] is False
    assert result["errors"] == []
    db.close.assert_called_once()


# 6. Invalid question index: services must not initialize

@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
def test_invalid_question_index_returns_error_without_initializing_services(
    mock_ai_service,
    mock_session,
):
    result = graph.generate_conclusion_node({
        "research_questions": [{"id": 1}],
        "current_question_index": 5,
        "session_id": 55,
        "errors": [],
    })

    assert result["conclusions"] == []
    assert len(result["errors"]) == 1
    assert result["errors"][0]["node"] == "generate_conclusion"
    assert "out of range" in result["errors"][0]["message"]

    mock_session.assert_not_called()
    mock_ai_service.assert_not_called()


# 7. Unexpected database/repository error: catch and close session

@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.get_findings_for_question")
def test_unexpected_error_is_caught_and_database_is_closed(
    mock_get_findings,
    mock_ai_service,
    mock_session,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_findings.side_effect = Exception("Database query failed")

    result = graph.generate_conclusion_node({
        "research_questions": [{"id": 1}],
        "current_question_index": 0,
        "session_id": 55,
        "errors": [],
    })

    assert result["conclusions"] == []
    assert any(
        "Unexpected error" in error["message"]
        for error in result["errors"]
    )

    db.close.assert_called_once()
