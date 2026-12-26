
from unittest.mock import Mock, call

import pytest

from backend.research import runner
from backend.research.cancellation import cancellation_manager


@pytest.fixture(autouse=True)
def clean_cancellation_manager():
    yield
    cancellation_manager.clear(123)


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

    transition_status = Mock(return_value=True)
    log_error = Mock()

    monkeypatch.setattr(
        runner.repositories,
        "transition_session_status",
        transition_status,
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

    assert transition_status.call_args_list == [
        call(first_db, 123, ["planning"], "researching"),
        call(
            failure_db,
            123,
            ["planning", "researching"],
            "failed",
        ),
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

    transition_status = Mock(return_value=True)

    monkeypatch.setattr(
        runner.repositories,
        "transition_session_status",
        transition_status,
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

    assert transition_status.call_args_list == [
        call(first_db, 123, ["planning"], "researching"),
        call(result_db, 123, ["researching"], "complete"),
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

    transition_status = Mock(return_value=True)

    monkeypatch.setattr(
        runner.repositories,
        "transition_session_status",
        transition_status,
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

    assert transition_status.call_args_list == [
        call(first_db, 123, ["planning"], "researching"),
        call(result_db, 123, ["researching"], "failed"),
    ]

    first_db.close.assert_called_once()
    result_db.close.assert_called_once()


def test_pipeline_cancels_before_graph_starts(monkeypatch):
    db = Mock()

    monkeypatch.setattr(
        runner,
        "SessionLocal",
        Mock(return_value=db),
    )

    transition_status = Mock(return_value=True)

    monkeypatch.setattr(
        runner.repositories,
        "transition_session_status",
        transition_status,
    )

    graph_builder = Mock()

    monkeypatch.setattr(
        runner,
        "build_research_graph",
        graph_builder,
    )

    event = cancellation_manager.register(123)
    event.set()

    runner.run_research_pipeline(
        session_id=123,
        original_question="Test research question",
    )

    transition_status.assert_called_once_with(
        db,
        123,
        ["planning", "researching", "cancelling"],
        "cancelled",
    )

    graph_builder.assert_not_called()
    db.close.assert_called_once()


def test_pipeline_cancels_after_graph_execution(monkeypatch):
    first_db = Mock()
    cancellation_db = Mock()

    monkeypatch.setattr(
        runner,
        "SessionLocal",
        Mock(side_effect=[first_db, cancellation_db]),
    )

    transition_status = Mock(return_value=True)

    monkeypatch.setattr(
        runner.repositories,
        "transition_session_status",
        transition_status,
    )

    event = cancellation_manager.register(123)

    graph = Mock()

    def invoke_and_cancel(*args, **kwargs):
        event.set()
        return {"errors": []}

    graph.invoke.side_effect = invoke_and_cancel

    monkeypatch.setattr(
        runner,
        "build_research_graph",
        Mock(return_value=graph),
    )

    runner.run_research_pipeline(
        session_id=123,
        original_question="Test research question",
    )

    assert transition_status.call_args_list == [
        call(first_db, 123, ["planning"], "researching"),
        call(
            cancellation_db,
            123,
            ["planning", "researching", "cancelling"],
            "cancelled",
        ),
    ]

    first_db.close.assert_called_once()
    cancellation_db.close.assert_called_once()


def test_pipeline_does_not_start_if_session_status_changed(
    monkeypatch,
):
    first_db = Mock()
    second_db = Mock()
    third_db = Mock()

    monkeypatch.setattr(
        runner,
        "SessionLocal",
        Mock(side_effect=[first_db, second_db, third_db]),
    )

    monkeypatch.setattr(
        runner.repositories,
        "transition_session_status",
        Mock(return_value=False),
    )

    monkeypatch.setattr(
        runner.repositories,
        "get_research_session",
        Mock(return_value=Mock(status="cancelling")),
    )

    graph_builder = Mock()

    monkeypatch.setattr(
        runner,
        "build_research_graph",
        graph_builder,
    )

    runner.run_research_pipeline(
        session_id=123,
        original_question="Test research question",
    )

    graph_builder.assert_not_called()

    first_db.close.assert_called_once()
    second_db.close.assert_called_once()
    third_db.close.assert_called_once()
