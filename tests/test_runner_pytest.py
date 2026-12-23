
from unittest.mock import Mock, call

import pytest

from backend.research import runner


@pytest.mark.parametrize(
    "failure_location",
    ["graph_construction", "graph_execution"],
)
def test_pipeline_failure_updates_status_and_logs_error(
    monkeypatch,
    failure_location,
):
    first_db = Mock()
    failure_db = Mock()

    monkeypatch.setattr(
        runner,
        "SessionLocal",
        Mock(side_effect=[first_db, failure_db]),
    )

    update_status = Mock()
    log_error = Mock()

    monkeypatch.setattr(
        runner.repositories,
        "update_session_status",
        update_status,
    )
    monkeypatch.setattr(
        runner.repositories,
        "log_pipeline_error",
        log_error,
    )

    error_message = f"{failure_location} failed"

    if failure_location == "graph_construction":
        monkeypatch.setattr(
            runner,
            "build_research_graph",
            Mock(side_effect=RuntimeError(error_message)),
        )
    else:
        graph = Mock()
        graph.invoke.side_effect = RuntimeError(error_message)

        monkeypatch.setattr(
            runner,
            "build_research_graph",
            Mock(return_value=graph),
        )

    runner.run_research_pipeline(
        session_id=123,
        original_question="Test research question",
    )

    assert update_status.call_args_list == [
        call(first_db, 123, "researching"),
        call(failure_db, 123, "failed"),
    ]

    log_error.assert_called_once_with(
        failure_db,
        123,
        node="pipeline",
        detail=error_message,
    )

    first_db.close.assert_called_once()
    failure_db.close.assert_called_once()


def test_pipeline_completes_when_all_questions_have_findings(
    monkeypatch,
):
    first_db = Mock()
    result_db = Mock()

    monkeypatch.setattr(
        runner,
        "SessionLocal",
        Mock(side_effect=[first_db, result_db]),
    )

    update_status = Mock()

    monkeypatch.setattr(
        runner.repositories,
        "update_session_status",
        update_status,
    )

    graph = Mock()
    graph.invoke.return_value = {"errors": []}

    monkeypatch.setattr(
        runner,
        "build_research_graph",
        Mock(return_value=graph),
    )

    question = Mock(id=10)

    monkeypatch.setattr(
        runner.repositories,
        "get_research_questions_for_session",
        Mock(return_value=[question]),
    )

    monkeypatch.setattr(
        runner.repositories,
        "get_findings_for_question",
        Mock(return_value=[Mock(id=20)]),
    )

    runner.run_research_pipeline(
        session_id=123,
        original_question="Test research question",
    )

    assert update_status.call_args_list == [
        call(first_db, 123, "researching"),
        call(result_db, 123, "complete"),
    ]

    first_db.close.assert_called_once()
    result_db.close.assert_called_once()


def test_pipeline_fails_when_no_research_questions_are_created(
    monkeypatch,
):
    first_db = Mock()
    result_db = Mock()

    monkeypatch.setattr(
        runner,
        "SessionLocal",
        Mock(side_effect=[first_db, result_db]),
    )

    update_status = Mock()

    monkeypatch.setattr(
        runner.repositories,
        "update_session_status",
        update_status,
    )

    graph = Mock()
    graph.invoke.return_value = {"errors": []}

    monkeypatch.setattr(
        runner,
        "build_research_graph",
        Mock(return_value=graph),
    )

    monkeypatch.setattr(
        runner.repositories,
        "get_research_questions_for_session",
        Mock(return_value=[]),
    )

    runner.run_research_pipeline(
        session_id=123,
        original_question="Test research question",
    )

    assert update_status.call_args_list == [
        call(first_db, 123, "researching"),
        call(result_db, 123, "failed"),
    ]

    first_db.close.assert_called_once()
    result_db.close.assert_called_once()
