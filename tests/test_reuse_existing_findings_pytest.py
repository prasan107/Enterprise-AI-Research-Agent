from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.research import graph


@patch("backend.db.repositories.create_finding")
@patch("backend.db.repositories.get_finding")
@patch("backend.db.database.SessionLocal")
def test_reuses_finding_and_preserves_source_traceability(
    mock_session,
    mock_get_finding,
    mock_create_finding,
):
    db = MagicMock()
    mock_session.return_value = db

    original = SimpleNamespace(
        id=10,
        source_id=100,
        claim="Original research claim.",
        category="Technology",
        confidence=0.9,
    )

    copied = SimpleNamespace(
        id=20,
        claim=original.claim,
        source_id=original.source_id,
    )

    mock_get_finding.return_value = original
    mock_create_finding.return_value = copied

    result = graph.reuse_existing_findings_node({
        "research_questions": [{"id": 5}],
        "current_question_index": 0,
        "existing_findings": [{
            "finding_id": 10,
            "research_question_id": 3,
        }],
        "errors": [],
    })

    mock_get_finding.assert_called_once_with(db, 10)

    mock_create_finding.assert_called_once_with(
        db,
        research_question_id=5,
        source_id=100,
        claim="Original research claim.",
        category="Technology",
        confidence=0.9,
    )

    assert result["existing_findings"] == [{
        "id": 20,
        "claim": "Original research claim.",
        "source_id": 100,
        "reused_from_finding_id": 10,
    }]
    assert result["errors"] == []

    db.close.assert_called_once()


@patch("backend.db.repositories.create_finding")
@patch("backend.db.repositories.get_finding")
@patch("backend.db.database.SessionLocal")
def test_skips_finding_already_belonging_to_current_question(
    mock_session,
    mock_get_finding,
    mock_create_finding,
):
    db = MagicMock()
    mock_session.return_value = db

    result = graph.reuse_existing_findings_node({
        "research_questions": [{"id": 5}],
        "current_question_index": 0,
        "existing_findings": [{
            "finding_id": 10,
            "research_question_id": 5,
        }],
        "errors": [],
    })

    assert result["existing_findings"] == []
    assert result["errors"] == []

    mock_get_finding.assert_not_called()
    mock_create_finding.assert_not_called()
    db.close.assert_called_once()


@patch("backend.db.repositories.create_finding")
@patch("backend.db.repositories.get_finding")
@patch("backend.db.database.SessionLocal")
def test_missing_original_finding_is_skipped_with_error(
    mock_session,
    mock_get_finding,
    mock_create_finding,
):
    db = MagicMock()
    mock_session.return_value = db
    mock_get_finding.return_value = None

    result = graph.reuse_existing_findings_node({
        "research_questions": [{"id": 5}],
        "current_question_index": 0,
        "existing_findings": [{
            "finding_id": 999,
            "research_question_id": 3,
        }],
        "errors": [],
    })

    mock_get_finding.assert_called_once_with(db, 999)
    mock_create_finding.assert_not_called()

    assert result["existing_findings"] == []
    assert len(result["errors"]) == 1
    assert "999" in result["errors"][0]["message"]
    assert "no longer exists" in result["errors"][0]["message"]

    db.close.assert_called_once()


@patch("backend.db.database.SessionLocal")
def test_invalid_question_index_returns_error_without_database(
    mock_session,
):
    result = graph.reuse_existing_findings_node({
        "research_questions": [{"id": 5}],
        "current_question_index": 1,
        "existing_findings": [],
        "errors": [],
    })

    assert "existing_findings" not in result
    assert len(result["errors"]) == 1
    assert result["errors"][0]["node"] == "reuse_existing_findings"
    assert "out of range" in result["errors"][0]["message"]

    mock_session.assert_not_called()
