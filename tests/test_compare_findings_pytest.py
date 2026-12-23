from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.research import graph


def make_finding(finding_id, source_id, claim):
    return SimpleNamespace(
        id=finding_id,
        source_id=source_id,
        claim=claim,
    )


@patch("backend.research.graph._compare_with_retry")
@patch("backend.db.repositories.create_finding_relationship")
@patch("backend.db.repositories.get_relationship_between")
@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
def test_comparison_uses_canonical_id_order(
    mock_ai,
    mock_session,
    mock_get_findings,
    mock_get_relationship,
    mock_create_relationship,
    mock_compare,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_findings.return_value = [
        make_finding(20, 1, "Claim B"),
        make_finding(10, 2, "Claim A"),
    ]

    mock_get_relationship.return_value = None
    mock_compare.return_value = {
        "relationship": "supports",
        "explanation": "Both claims are consistent.",
    }

    mock_create_relationship.side_effect = lambda db, **kwargs: SimpleNamespace(
        finding_a_id=kwargs["finding_a_id"],
        finding_b_id=kwargs["finding_b_id"],
        relationship_type=kwargs["relationship_type"],
        explanation=kwargs["explanation"],
    )

    result = graph.compare_findings_node({
        "research_questions": [{"id": 1}],
        "current_question_index": 0,
        "errors": [],
    })

    mock_get_relationship.assert_called_once_with(db, 10, 20)

    mock_create_relationship.assert_called_once()
    created_kwargs = mock_create_relationship.call_args.kwargs

    assert created_kwargs["finding_a_id"] == 10
    assert created_kwargs["finding_b_id"] == 20
    assert result["relationships"][0]["reused"] is False

    mock_compare.assert_called_once()
    db.close.assert_called_once()


@patch("backend.research.graph._compare_with_retry")
@patch("backend.db.repositories.create_finding_relationship")
@patch("backend.db.repositories.get_relationship_between")
@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
def test_existing_relationship_is_reused_without_llm_call(
    mock_ai,
    mock_session,
    mock_get_findings,
    mock_get_relationship,
    mock_create_relationship,
    mock_compare,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_findings.return_value = [
        make_finding(10, 1, "Claim A"),
        make_finding(20, 2, "Claim B"),
    ]

    existing = SimpleNamespace(
        finding_a_id=10,
        finding_b_id=20,
        relationship_type="contradicts",
        explanation="The claims disagree.",
    )

    mock_get_relationship.return_value = existing

    result = graph.compare_findings_node({
        "research_questions": [{"id": 1}],
        "current_question_index": 0,
        "errors": [],
    })

    assert len(result["relationships"]) == 1
    assert result["relationships"][0]["reused"] is True
    assert result["relationships"][0]["relationship"] == "contradicts"

    mock_compare.assert_not_called()
    mock_create_relationship.assert_not_called()
    db.close.assert_called_once()


@patch("backend.research.graph._compare_with_retry")
@patch("backend.db.repositories.create_finding_relationship")
@patch("backend.db.repositories.get_relationship_between")
@patch("backend.db.repositories.get_findings_for_question")
@patch("backend.db.database.SessionLocal")
@patch("backend.services.ai_service.AIService")
def test_reused_relationships_do_not_consume_comparison_limit(
    mock_ai,
    mock_session,
    mock_get_findings,
    mock_get_relationship,
    mock_create_relationship,
    mock_compare,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_findings.return_value = [
        make_finding(1, 1, "Claim A"),
        make_finding(2, 2, "Claim B"),
        make_finding(3, 3, "Claim C"),
    ]

    existing = SimpleNamespace(
        finding_a_id=1,
        finding_b_id=2,
        relationship_type="supports",
        explanation="Existing comparison.",
    )

    def find_existing(db, id_lo, id_hi):
        if (id_lo, id_hi) == (1, 2):
            return existing
        return None

    mock_get_relationship.side_effect = find_existing

    mock_compare.return_value = {
        "relationship": "partial_overlap",
        "explanation": "The claims partly overlap.",
    }

    mock_create_relationship.side_effect = lambda db, **kwargs: SimpleNamespace(
        finding_a_id=kwargs["finding_a_id"],
        finding_b_id=kwargs["finding_b_id"],
        relationship_type=kwargs["relationship_type"],
        explanation=kwargs["explanation"],
    )

    with patch.object(graph, "MAX_COMPARISONS_PER_QUESTION", 1):
        result = graph.compare_findings_node({
            "research_questions": [{"id": 1}],
            "current_question_index": 0,
            "errors": [],
        })

    assert result["relationships"][0]["reused"] is True

    new_relationships = [
        relationship
        for relationship in result["relationships"]
        if not relationship["reused"]
    ]

    assert len(new_relationships) == 1
    assert mock_compare.call_count == 1
    assert mock_create_relationship.call_count == 1
    db.close.assert_called_once()


def test_cross_source_pairs_are_prioritized():
    db = MagicMock()

    findings = [
        make_finding(1, 100, "Claim A"),
        make_finding(2, 100, "Claim B"),
        make_finding(3, 200, "Claim C"),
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
            return_value={
                "relationship": "supports",
                "explanation": "Claims are consistent.",
            },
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

    # Cross-source pairs (1, 3) and (2, 3) must come
    # before the same-source pair (1, 2).
    compared_pairs = [
        (call.kwargs["finding_a_id"], call.kwargs["finding_b_id"])
        for call in mock_create.call_args_list
    ]

    assert compared_pairs == [(1, 3), (2, 3), (1, 2)]
    assert len(result["relationships"]) == 3
    assert result["errors"] == []

    mock_compare.assert_called_once() if False else None
    assert mock_compare.call_count == 3
    db.close.assert_called_once()


def test_comparison_count_never_exceeds_maximum_limit():
    db = MagicMock()

    findings = [
        make_finding(i, i, f"Claim {i}")
        for i in range(1, 6)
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
            return_value={
                "relationship": "supports",
                "explanation": "Claims are consistent.",
            },
        ) as mock_compare,
        patch(
            "backend.db.repositories.create_finding_relationship",
            side_effect=create_relationship,
        ) as mock_create,
        patch.object(graph, "MAX_COMPARISONS_PER_QUESTION", 2),
    ):
        result = graph.compare_findings_node({
            "research_questions": [{"id": 1}],
            "current_question_index": 0,
            "errors": [],
        })

    assert mock_compare.call_count == 2
    assert mock_create.call_count == 2
    assert len(result["relationships"]) == 2
    assert result["errors"] == []

    db.close.assert_called_once()
