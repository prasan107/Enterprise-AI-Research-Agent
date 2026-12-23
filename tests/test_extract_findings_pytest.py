
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.research import graph


@patch("backend.services.chroma_service.get_chroma_service")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.create_finding")
@patch("backend.db.repositories.get_source")
@patch("backend.db.database.SessionLocal")
def test_valid_finding_is_saved_and_returned(
    mock_session,
    mock_get_source,
    mock_create_finding,
    mock_ai_service,
    mock_chroma_service,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_source.return_value = SimpleNamespace(
        raw_content="The study reports improved healthcare delivery."
    )

    mock_ai = mock_ai_service.return_value
    mock_ai.extract_findings.return_value = [
        {
            "claim": "Healthcare delivery improved.",
            "category": "Performance",
            "confidence": "High",
        }
    ]

    mock_finding = SimpleNamespace(id=101)
    mock_create_finding.return_value = mock_finding

    mock_chroma = mock_chroma_service.return_value

    result = graph.extract_findings_node({
        "research_questions": [
            {
                "id": 1,
                "sub_question": "What improved?",
                "dimension": "Performance",
            }
        ],
        "current_question_index": 0,
        "stored_source_ids": [10],
        "errors": [],
    })

    mock_create_finding.assert_called_once_with(
        db,
        research_question_id=1,
        source_id=10,
        claim="Healthcare delivery improved.",
        category="Performance",
        confidence="High",
    )

    mock_chroma.add_finding.assert_called_once_with(
        finding_id=101,
        claim="Healthcare delivery improved.",
        research_question_id=1,
        source_id=10,
        dimension="Performance",
    )

    assert result["extracted_findings"] == [
        {
            "id": 101,
            "claim": "Healthcare delivery improved.",
            "category": "Performance",
            "confidence": "High",
            "source_id": 10,
        }
    ]

    assert result["errors"] == []
    db.close.assert_called_once()


@patch("backend.services.chroma_service.get_chroma_service")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.create_finding")
@patch("backend.db.repositories.get_source")
@patch("backend.db.database.SessionLocal")
def test_invalid_findings_are_skipped(
    mock_session,
    mock_get_source,
    mock_create_finding,
    mock_ai_service,
    mock_chroma_service,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_source.return_value = SimpleNamespace(
        raw_content="Sample research content."
    )

    mock_ai = mock_ai_service.return_value
    mock_ai.extract_findings.return_value = [
        {
            "claim": "",
            "category": "Performance",
            "confidence": "High",
        },
        {
            "claim": "A valid-looking claim.",
            "category": "",
            "confidence": "High",
        },
        {
            "claim": "Another claim.",
            "category": "Performance",
            "confidence": "Unknown",
        },
    ]

    result = graph.extract_findings_node({
        "research_questions": [
            {
                "id": 1,
                "sub_question": "What does the study report?",
                "dimension": "Performance",
            }
        ],
        "current_question_index": 0,
        "stored_source_ids": [10],
        "errors": [],
    })

    assert result["extracted_findings"] == []
    assert len(result["errors"]) == 3

    mock_create_finding.assert_not_called()
    mock_chroma_service.return_value.add_finding.assert_not_called()

    db.close.assert_called_once()


@patch("backend.services.chroma_service.get_chroma_service")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.get_source")
@patch("backend.db.database.SessionLocal")
def test_missing_and_empty_sources_are_skipped(
    mock_session,
    mock_get_source,
    mock_ai_service,
    mock_chroma_service,
):
    db = MagicMock()
    mock_session.return_value = db

    empty_source = SimpleNamespace(raw_content="   ")

    def get_source_side_effect(db, source_id):
        if source_id == 10:
            return None
        if source_id == 20:
            return empty_source

    mock_get_source.side_effect = get_source_side_effect

    result = graph.extract_findings_node({
        "research_questions": [
            {
                "id": 1,
                "sub_question": "What does the study report?",
                "dimension": "Performance",
            }
        ],
        "current_question_index": 0,
        "stored_source_ids": [10, 20],
        "errors": [],
    })

    assert result["extracted_findings"] == []
    assert len(result["errors"]) == 2

    mock_ai_service.return_value.extract_findings.assert_not_called()
    mock_chroma_service.return_value.add_finding.assert_not_called()

    db.close.assert_called_once()


@patch("backend.services.chroma_service.get_chroma_service")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.create_finding")
@patch("backend.db.repositories.get_source")
@patch("backend.db.database.SessionLocal")
def test_chroma_failure_does_not_discard_saved_finding(
    mock_session,
    mock_get_source,
    mock_create_finding,
    mock_ai_service,
    mock_chroma_service,
):
    db = MagicMock()
    mock_session.return_value = db

    mock_get_source.return_value = SimpleNamespace(
        raw_content="Research content."
    )

    mock_ai_service.return_value.extract_findings.return_value = [
        {
            "claim": "Supply chain resilience improved.",
            "category": "Resilience",
            "confidence": "High",
        }
    ]

    mock_create_finding.return_value = SimpleNamespace(id=101)

    mock_chroma_service.return_value.add_finding.side_effect = Exception(
        "ChromaDB unavailable"
    )

    result = graph.extract_findings_node({
        "research_questions": [
            {
                "id": 1,
                "sub_question": "What improved?",
                "dimension": "Resilience",
            }
        ],
        "current_question_index": 0,
        "stored_source_ids": [10],
        "errors": [],
    })

    assert len(result["extracted_findings"]) == 1
    assert result["extracted_findings"][0]["id"] == 101

    assert len(result["errors"]) == 1
    assert "ChromaDB embedding failed" in result["errors"][0]["message"]

    mock_create_finding.assert_called_once()
    mock_chroma_service.return_value.add_finding.assert_called_once()

    db.close.assert_called_once()


@patch("backend.services.chroma_service.get_chroma_service")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.create_finding")
@patch("backend.db.repositories.get_source")
@patch("backend.db.database.SessionLocal")
def test_extraction_failure_on_one_source_does_not_stop_next_source(
    mock_session,
    mock_get_source,
    mock_create_finding,
    mock_ai_service,
    mock_chroma_service,
):
    db = MagicMock()
    mock_session.return_value = db

    def get_source_side_effect(db, source_id):
        return SimpleNamespace(raw_content=f"Content for source {source_id}")

    mock_get_source.side_effect = get_source_side_effect

    def extract_side_effect(content, question):
        if "source 10" in content:
            raise Exception("Extraction service unavailable")

        return [
            {
                "claim": "Healthcare supply improved.",
                "category": "Performance",
                "confidence": "High",
            }
        ]

    mock_ai_service.return_value.extract_findings.side_effect = extract_side_effect

    mock_create_finding.return_value = SimpleNamespace(id=202)

    result = graph.extract_findings_node({
        "research_questions": [
            {
                "id": 1,
                "sub_question": "What improved?",
                "dimension": "Performance",
            }
        ],
        "current_question_index": 0,
        "stored_source_ids": [10, 20],
        "errors": [],
    })

    assert len(result["extracted_findings"]) == 1

    assert result["extracted_findings"][0]["source_id"] == 20
    assert result["extracted_findings"][0]["id"] == 202

    assert len(result["errors"]) == 1
    assert "Failed to extract findings from source id 10" in result["errors"][0]["message"]

    assert mock_ai_service.return_value.extract_findings.call_count == 2
    assert mock_create_finding.call_count == 1

    db.close.assert_called_once()


@patch("backend.services.chroma_service.get_chroma_service")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.repositories.get_source")
@patch("backend.db.database.SessionLocal")
def test_source_content_is_truncated_before_ai_extraction(
    mock_session,
    mock_get_source,
    mock_ai_service,
    mock_chroma_service,
):
    db = MagicMock()
    mock_session.return_value = db

    raw_content = "A" * (graph.MAX_SOURCE_CONTENT_CHARS + 1000)

    mock_get_source.return_value = SimpleNamespace(
        raw_content=raw_content
    )

    mock_ai_service.return_value.extract_findings.return_value = []

    graph.extract_findings_node({
        "research_questions": [
            {
                "id": 1,
                "sub_question": "What does the source report?",
                "dimension": "Research",
            }
        ],
        "current_question_index": 0,
        "stored_source_ids": [10],
        "errors": [],
    })

    passed_content = (
        mock_ai_service.return_value.extract_findings.call_args.args[0]
    )

    assert len(passed_content) == graph.MAX_SOURCE_CONTENT_CHARS
    assert passed_content == raw_content[:graph.MAX_SOURCE_CONTENT_CHARS]

    db.close.assert_called_once()

@patch("backend.services.chroma_service.get_chroma_service")
@patch("backend.services.ai_service.AIService")
@patch("backend.db.database.SessionLocal")
def test_invalid_question_index_returns_error_without_initializing_services(
    mock_session,
    mock_ai_service,
    mock_chroma_service,
):
    result = graph.extract_findings_node({
        "research_questions": [
            {
                "id": 1,
                "sub_question": "What does the source report?",
                "dimension": "Research",
            }
        ],
        "current_question_index": 5,
        "stored_source_ids": [10],
        "errors": [],
    })

    assert result["extracted_findings"] == []
    assert len(result["errors"]) == 1

    mock_session.assert_not_called()
    mock_ai_service.assert_not_called()
    mock_chroma_service.assert_not_called()