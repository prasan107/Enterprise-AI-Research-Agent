from unittest.mock import MagicMock, patch

from backend.research import graph


@patch("backend.research.graph.get_chroma_service")
def test_coverage_sufficient_with_three_findings_from_two_sources(mock_chroma):
    chroma = MagicMock()
    mock_chroma.return_value = chroma

    chroma.search_similar_findings.return_value = [
        {"finding_id": 1, "source_id": 10, "dimension": "Cost"},
        {"finding_id": 2, "source_id": 10, "dimension": "cost"},
        {"finding_id": 3, "source_id": 20, "dimension": " COST "},
    ]

    result = graph.check_existing_knowledge_node({
        "research_questions": [{
            "sub_question": "What are the costs?",
            "dimension": "cost",
        }],
        "current_question_index": 0,
    })

    assert len(result["existing_findings"]) == 3
    assert result["coverage_sufficient"] is True

    chroma.search_similar_findings.assert_called_once_with(
        query_text="What are the costs?",
        n_results=5,
        similarity_threshold=0.68,
    )


@patch("backend.research.graph.get_chroma_service")
def test_coverage_insufficient_with_only_one_source(mock_chroma):
    chroma = MagicMock()
    mock_chroma.return_value = chroma

    chroma.search_similar_findings.return_value = [
        {"finding_id": 1, "source_id": 10, "dimension": "cost"},
        {"finding_id": 2, "source_id": 10, "dimension": "cost"},
        {"finding_id": 3, "source_id": 10, "dimension": "cost"},
    ]

    result = graph.check_existing_knowledge_node({
        "research_questions": [{
            "sub_question": "What are the costs?",
            "dimension": "cost",
        }],
        "current_question_index": 0,
    })

    assert len(result["existing_findings"]) == 3
    assert result["coverage_sufficient"] is False


@patch("backend.research.graph.get_chroma_service")
def test_coverage_insufficient_when_dimension_does_not_match(mock_chroma):
    chroma = MagicMock()
    mock_chroma.return_value = chroma

    chroma.search_similar_findings.return_value = [
        {"finding_id": 1, "source_id": 10, "dimension": "cost"},
        {"finding_id": 2, "source_id": 20, "dimension": "risk"},
        {"finding_id": 3, "source_id": 30, "dimension": "benefits"},
    ]

    result = graph.check_existing_knowledge_node({
        "research_questions": [{
            "sub_question": "What are the costs?",
            "dimension": "cost",
        }],
        "current_question_index": 0,
    })

    assert len(result["existing_findings"]) == 1
    assert result["coverage_sufficient"] is False


@patch("backend.research.graph.get_chroma_service")
def test_invalid_question_index_returns_error(mock_chroma):
    result = graph.check_existing_knowledge_node({
        "research_questions": [{
            "sub_question": "What are the costs?",
            "dimension": "cost",
        }],
        "current_question_index": 1,
    })

    assert result["existing_findings"] == []
    assert result["coverage_sufficient"] is False
    assert "out of range" in result["errors"][0]["message"]
    mock_chroma.assert_not_called()


@patch("backend.research.graph.get_chroma_service")
def test_chroma_search_exception_is_handled(mock_chroma):
    chroma = MagicMock()
    mock_chroma.return_value = chroma
    chroma.search_similar_findings.side_effect = RuntimeError("Chroma unavailable")

    result = graph.check_existing_knowledge_node({
        "research_questions": [{
            "sub_question": "What are the costs?",
            "dimension": "cost",
        }],
        "current_question_index": 0,
    })

    assert result["existing_findings"] == []
    assert result["coverage_sufficient"] is False
    assert "Chroma unavailable" in result["errors"][0]["message"]
