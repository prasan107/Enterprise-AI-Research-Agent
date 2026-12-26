
"""
Runs the compiled research graph as a FastAPI background task.

Session status transitions are conditional so a cancellation request
cannot accidentally be overwritten by completion or failure.
"""

import logging

from backend.db.database import SessionLocal
from backend.db import repositories
from backend.research.graph import build_research_graph
from backend.research.cancellation import (
    ResearchCancelled,
    cancellation_manager,
)

logger = logging.getLogger(__name__)


def _transition_status(
    session_id: int,
    allowed_statuses: list[str],
    new_status: str,
) -> bool:
    """Perform a conditional session-status transition."""

    db = SessionLocal()

    try:
        return repositories.transition_session_status(
            db,
            session_id,
            allowed_statuses,
            new_status,
        )
    finally:
        db.close()


def _finalize_cancelled(session_id: int) -> None:
    """Mark an active or cancelling session as cancelled."""

    _transition_status(
        session_id,
        ["planning", "researching", "cancelling"],
        "cancelled",
    )

    logger.info("Research session %s was cancelled.", session_id)


def _handle_pipeline_failure(
    session_id: int,
    exc: Exception,
) -> None:
    """Record a pipeline failure without overwriting cancellation."""

    logger.exception(
        "Research pipeline failed for session %s",
        session_id,
        exc_info=exc,
    )

    db = SessionLocal()

    try:
        # If cancellation was requested, cancellation takes priority.
        if cancellation_manager.is_cancelled(session_id):
            repositories.transition_session_status(
                db,
                session_id,
                ["planning", "researching", "cancelling"],
                "cancelled",
            )
            return

        transitioned = repositories.transition_session_status(
            db,
            session_id,
            ["planning", "researching"],
            "failed",
        )

        # A concurrent cancellation may have changed the status.
        if not transitioned and cancellation_manager.is_cancelled(
            session_id
        ):
            repositories.transition_session_status(
                db,
                session_id,
                ["cancelling"],
                "cancelled",
            )

        repositories.log_pipeline_error(
            db,
            session_id,
            node="pipeline",
            detail=str(exc),
        )

    finally:
        db.close()


def run_research_pipeline(
    session_id: int,
    original_question: str,
) -> None:
    """
    Execute a research session and safely finalize its status.

    The cancellation event is registered by the API before scheduling
    this task. Direct invocations also register an event if necessary.
    """

    event = cancellation_manager.get(session_id)

    if event is None:
        event = cancellation_manager.register(session_id)

    try:
        # Start only if the session is still in its initial state.
        if event.is_set():
            _finalize_cancelled(session_id)
            return

        started = _transition_status(
            session_id,
            ["planning"],
            "researching",
        )

        if not started:
            db = SessionLocal()

            try:
                session = repositories.get_research_session(
                    db,
                    session_id,
                )

                if session is None:
                    logger.error(
                        "Research session %s does not exist.",
                        session_id,
                    )
                    return

                if session.status in ("cancelling", "cancelled"):
                    _finalize_cancelled(session_id)
                    return

                logger.warning(
                    "Research session %s was not started because "
                    "its status is '%s'.",
                    session_id,
                    session.status,
                )
                return

            finally:
                db.close()

        if event.is_set():
            _finalize_cancelled(session_id)
            return

        try:
            graph = build_research_graph()

            final_state = graph.invoke({
                "session_id": session_id,
                "original_question": original_question,
                "errors": [],
                "cancellation_event": event,
            })

        except ResearchCancelled:
            logger.info(
                "Research cancellation received for session %s.",
                session_id,
            )
            _finalize_cancelled(session_id)
            return

        except Exception as exc:
            if event.is_set():
                _finalize_cancelled(session_id)
            else:
                _handle_pipeline_failure(session_id, exc)
            return

        # Check cancellation before processing the graph result.
        if event.is_set():
            _finalize_cancelled(session_id)
            return

        db = SessionLocal()

        try:
            # Persist non-fatal errors reported by graph nodes.
            for err in final_state.get("errors", []):
                repositories.log_pipeline_error(
                    db,
                    session_id,
                    node=err.get("node", "unknown"),
                    detail=err.get("message", ""),
                )

            if event.is_set():
                repositories.transition_session_status(
                    db,
                    session_id,
                    ["researching", "cancelling"],
                    "cancelled",
                )
                return

            # SQLite is the reliable source of truth for total findings.
            questions = repositories.get_research_questions_for_session(
                db,
                session_id,
            )

            if not questions:
                repositories.transition_session_status(
                    db,
                    session_id,
                    ["researching"],
                    "failed",
                )
                return

            questions_without_findings = []

            for question in questions:
                if event.is_set():
                    repositories.transition_session_status(
                        db,
                        session_id,
                        ["researching", "cancelling"],
                        "cancelled",
                    )
                    return

                findings = repositories.get_findings_for_question(
                    db,
                    question.id,
                )

                if not findings:
                    questions_without_findings.append(question.id)

            if questions_without_findings:
                logger.error(
                    "Research session %s completed without findings "
                    "for question IDs: %s",
                    session_id,
                    questions_without_findings,
                )

                repositories.transition_session_status(
                    db,
                    session_id,
                    ["researching"],
                    "failed",
                )

            else:
                # This succeeds only if cancellation has not changed
                # the status from researching to cancelling.
                completed = repositories.transition_session_status(
                    db,
                    session_id,
                    ["researching"],
                    "complete",
                )

                if not completed and event.is_set():
                    repositories.transition_session_status(
                        db,
                        session_id,
                        ["cancelling"],
                        "cancelled",
                    )

        finally:
            db.close()

    finally:
        cancellation_manager.clear(session_id)
