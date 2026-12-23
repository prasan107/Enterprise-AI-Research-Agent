
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.research import graph


def make_finding(finding_id, source_id, claim):
    return SimpleNamespace(
        id=finding_id,
        source_id=source_id,
        claim=claim,
        category="Technology",
        confidence=0.9,
    )


def test_reuse_copy_failure_does_not_stop_next_finding():
    db = MagicMock()

    original_a = make_finding(10, 100, "First claim")
    original_b = make_finding(20, 200, "Second claim")

    copied_b = SimpleNamespace(
        id=30,
        claim="Second claim",
        source_id=200,
    )

    with (
        patch("backend.db.database.SessionLocal", return_value=db),
        patch(
            "backend.db.repositories.get_finding",
            side_effect=[original_a, original_b],
        ),
        patch(
            "backend.db.repositories.create_finding",
            side_effect=[RuntimeError("copy failed"), copied_b],
        ) as mock_create,
    ):
        result = graph.reuse_existing_findings_node({
            "research_questions": [{"id": 5}],
            "current_question_index": 0,
            "existing_findings": [
                {"finding_id": 10, "research_question_id": 3},
                {"finding_id": 20, "research_question_id": 3},
            ],
            "errors": [],
        })

    assert len(result["existing_findings"]) == 1
    assert result["existing_findings"][0]["id"] == 30
    assert result["existing_findings"][0]["reused_from_finding_id"] == 20

    assert len(result["errors"]) == 1
    assert "Failed to copy finding 10" in result["errors"][0]["message"]
    assert "copy failed" in result["errors"][0]["message"]

    assert mock_create.call_count == 2
    db.close.assert_called_once()


def test_compare_findings_invalid_question_index():
    with patch("backend.db.database.SessionLocal") as mock_session:
        result = graph.compare_findings_node({
            "research_questions": [{"id": 1}],
            "current_question_index": 1,
            "errors": [],
        })

    assert result["relationships"] == []
    assert len(result["errors"]) == 1
    assert result["errors"][0]["node"] == "compare_findings"
    assert "out of range" in result["errors"][0]["message"]

    mock_session.assert_not_called()


def test_compare_findings_returns_early_with_fewer_than_two_findings():
    db = MagicMock()

    with (
        patch("backend.db.database.SessionLocal", return_value=db),
        patch("backend.services.ai_service.AIService") as mock_ai,
        patch(
            "backend.db.repositories.get_findings_for_question",
            return_value=[make_finding(10, 1, "Only one claim")],
        ),
    ):
        result = graph.compare_findings_node({
            "research_questions": [{"id": 1}],
            "current_question_index": 0,
            "errors": [],
        })

    assert result["relationships"] == []
    assert result["errors"] == []

    mock_ai.assert_called_once()
    db.close.assert_called_once()


def test_compare_findings_handles_same_source_pair():
    db = MagicMock()

    with (
        patch("backend.db.database.SessionLocal", return_value=db),
        patch("backend.services.ai_service.AIService"),
        patch(
            "backend.db.repositories.get_findings_for_question",
            return_value=[
                make_finding(10, 1, "Claim A"),
                make_finding(20, 1, "Claim B"),
            ],
        ),
        patch(
            "backend.db.repositories.get_relationship_between",
            return_value=None,
        ),
        patch(
            "backend.research.graph._compare_with_retry",
            return_value={
                "relationship": "supports",
                "explanation": "The claims agree.",
            },
        ) as mock_compare,
        patch(
            "backend.db.repositories.create_finding_relationship",
            side_effect=lambda db, **kwargs: SimpleNamespace(
                finding_a_id=kwargs["finding_a_id"],
                finding_b_id=kwargs["finding_b_id"],
                relationship_type=kwargs["relationship_type"],
                explanation=kwargs["explanation"],
            ),
        ) as mock_create,
    ):
        result = graph.compare_findings_node({
            "research_questions": [{"id": 1}],
            "current_question_index": 0,
            "errors": [],
        })

    assert len(result["relationships"]) == 1
    assert result["relationships"][0]["reused"] is False

    mock_compare.assert_called_once()
    mock_create.assert_called_once()
    db.close.assert_called_once()


def test_comparison_failure_does_not_stop_remaining_pairs():
    db = MagicMock()

    findings = [
        make_finding(10, 1, "Claim A"),
        make_finding(20, 2, "Claim B"),
        make_finding(30, 3, "Claim C"),
    ]

    def create_relationship(db, **kwargs):
        return SimpleNamespace(
            finding_a_id=kwargs["finding_a_id"],
            finding_b_id=kwargs["finding_b_id"],
            relationship_type=kwargs["relationship_type"],
            explanation=kwargs["explanation"],
        )

    with (
        patch("backend.db.database.SessionLocal", return_value=db),
        patch("backend.services.ai_service.AIService"),
        patch(
            "backend.db.repositories.get_findings_for_question",
            return_value=findings,
        ),
        patch(
            "backend.db.repositories.get_relationship_between",
            return_value=None,
        ),
        patch(
            "backend.research.graph._compare_with_retry",
            side_effect=[
                RuntimeError("temporary comparison failure"),
                {
                    "relationship": "supports",
                    "explanation": "Second pair agrees.",
                },
                {
                    "relationship": "contradicts",
                    "explanation": "Third pair disagrees.",
                },
            ],
        ) as mock_compare,
        patch(
            "backend.db.repositories.create_finding_relationship",
            side_effect=create_relationship,
        ) as mock_create,
    ):
        result = graph.compare_findings_node({
            "research_questions": [{"id": 1}],
            "current_question_index": 0,
            "errors": [],
        })

    assert mock_compare.call_count == 3
    assert mock_create.call_count == 2

    assert len(result["relationships"]) == 2
    assert len(result["errors"]) == 1

    assert "Failed comparing findings 10 and 20" in (
        result["errors"][0]["message"]
    )
    assert "temporary comparison failure" in (
        result["errors"][0]["message"]
    )

    db.close.assert_called_once()


def test_detect_contradictions_handles_relationship_processing_error():
    db = MagicMock()

    class BrokenRelationship:
        id = 100
        finding_b_id = 20
        explanation = "Malformed relationship"

        @property
        def finding_a_id(self):
            raise RuntimeError("invalid finding reference")

    finding_a = make_finding(10, 1, "Claim A")
    finding_b = make_finding(20, 2, "Claim B")

    with (
        patch("backend.db.database.SessionLocal", return_value=db),
        patch(
            "backend.db.repositories.get_contradictions_for_question",
            return_value=[BrokenRelationship()],
        ),
        patch(
            "backend.db.repositories.get_findings_for_question",
            return_value=[finding_a, finding_b],
        ),
    ):
        result = graph.detect_contradictions_node({
            "research_questions": [{"id": 5}],
            "current_question_index": 0,
            "errors": [],
        })

    assert result["contradictions"] == []
    assert result["contradictions_flagged"] is False

    assert len(result["errors"]) == 1
    assert "Failed to process relationship 100" in (
        result["errors"][0]["message"]
    )
    assert "invalid finding reference" in (
        result["errors"][0]["message"]
    )

    db.close.assert_called_once()
