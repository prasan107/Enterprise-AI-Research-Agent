from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.research import graph


@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.repositories.get_contradictions_for_question")
@patch("backend.db.database.SessionLocal")
def test_detects_contradiction_and_returns_both_claims(
    mock_session,
    mock_get_contradictions,
    mock_get_findings,
):
    db = MagicMock()
    mock_session.return_value = db

    finding_a = SimpleNamespace(
        id=10,
        claim="AI improves productivity.",
        source_id=1,
    )
    finding_b = SimpleNamespace(
        id=20,
        claim="AI reduces productivity.",
        source_id=2,
    )
    relationship = SimpleNamespace(
        id=100,
        finding_a_id=10,
        finding_b_id=20,
        explanation="The claims disagree.",
    )

    mock_get_findings.return_value = [finding_a, finding_b]
    mock_get_contradictions.return_value = [relationship]

    result = graph.detect_contradictions_node({
        "research_questions": [{"id": 5}],
        "current_question_index": 0,
        "errors": [],
    })

    assert result["contradictions_flagged"] is True
    assert len(result["contradictions"]) == 1

    contradiction = result["contradictions"][0]

    assert contradiction["finding_a_claim"] == "AI improves productivity."
    assert contradiction["finding_b_claim"] == "AI reduces productivity."
    assert contradiction["finding_a_source_id"] == 1
    assert contradiction["finding_b_source_id"] == 2
    assert contradiction["explanation"] == "The claims disagree."

    db.close.assert_called_once()


@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.repositories.get_contradictions_for_question")
@patch("backend.db.database.SessionLocal")
def test_returns_false_when_no_contradictions_exist(
    mock_session,
    mock_get_contradictions,
    mock_get_findings,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_findings.return_value = [
        SimpleNamespace(id=10, claim="Claim A.", source_id=1),
        SimpleNamespace(id=20, claim="Claim B.", source_id=2),
    ]
    mock_get_contradictions.return_value = []

    result = graph.detect_contradictions_node({
        "research_questions": [{"id": 5}],
        "current_question_index": 0,
        "errors": [],
    })

    assert result["contradictions"] == []
    assert result["contradictions_flagged"] is False
    assert result["errors"] == []

    db.close.assert_called_once()


@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.repositories.get_contradictions_for_question")
@patch("backend.db.database.SessionLocal")
def test_skips_relationship_when_finding_is_missing(
    mock_session,
    mock_get_contradictions,
    mock_get_findings,
):
    db = MagicMock()
    mock_session.return_value = db

    finding_a = SimpleNamespace(
        id=10,
        claim="Claim A.",
        source_id=1,
    )

    relationship = SimpleNamespace(
        id=100,
        finding_a_id=10,
        finding_b_id=999,
        explanation="Missing finding test.",
    )

    mock_get_findings.return_value = [finding_a]
    mock_get_contradictions.return_value = [relationship]

    result = graph.detect_contradictions_node({
        "research_questions": [{"id": 5}],
        "current_question_index": 0,
        "errors": [],
    })

    assert result["contradictions"] == []
    assert result["contradictions_flagged"] is False
    assert len(result["errors"]) == 1
    assert "Could not resolve findings" in result["errors"][0]["message"]

    db.close.assert_called_once()


@patch("backend.db.database.SessionLocal")
def test_invalid_question_index_returns_error_without_database(
    mock_session,
):
    result = graph.detect_contradictions_node({
        "research_questions": [{"id": 5}],
        "current_question_index": 1,
        "errors": [],
    })

    assert result["contradictions"] == []
    assert result["contradictions_flagged"] is False
    assert len(result["errors"]) == 1
    assert result["errors"][0]["node"] == "detect_contradictions"

    mock_session.assert_not_called()
