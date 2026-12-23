"""
Runs the compiled research graph as a background task, decoupled from
any FastAPI request/response lifecycle.

Session status is updated here (planning -> researching -> complete |
failed) using its own SQLAlchemy session - never the request-scoped
session from a FastAPI endpoint, since that session is closed the
moment the HTTP response is sent, before this function even starts
running.
"""
import logging

from backend.db.database import SessionLocal
from backend.db import repositories
from backend.research.graph import build_research_graph

logger = logging.getLogger(__name__)


def run_research_pipeline(session_id: int, original_question: str) -> None:
    db = SessionLocal()
    try:
        repositories.update_session_status(db, session_id, "researching")
    finally:
        db.close()

    try:
        graph = build_research_graph()
        final_state = graph.invoke({
            "session_id": session_id,
            "original_question": original_question,
            "errors": [],
        })

    except Exception as exc:
        logger.exception(
            "Research pipeline failed for session %s", session_id
        )
        db = SessionLocal()
        try:
            repositories.update_session_status(db, session_id, "failed")
            repositories.log_pipeline_error(
                db,
                session_id,
                node="pipeline",
                detail=str(exc),
            )
        finally:
            db.close()
        return

    db = SessionLocal()
    try:
        # Persist every non-fatal error reported by graph nodes.
        for err in final_state.get("errors", []):
            repositories.log_pipeline_error(
                db,
                session_id,
                node=err.get("node", "unknown"),
                detail=err.get("message", ""),
            )

        # Determine whether the pipeline produced usable research output.
        # ResearchState's list fields (extracted_findings, conclusions,
        # etc.) are NOT LangGraph accumulators - each node just returns
        # its own slice, so final_state only reflects the LAST research
        # question processed, not the session total. SQLite via
        # repositories is the only reliable source of truth here.
        questions = repositories.get_research_questions_for_session(
            db, session_id
        )

        if not questions:
            repositories.update_session_status(
                db,
                session_id,
                "failed",
            )
            return

        questions_without_findings = []

        for rq in questions:
            findings = repositories.get_findings_for_question(
                db,
                rq.id,
            )

            if not findings:
                questions_without_findings.append(rq.id)

        if questions_without_findings:
            logger.error(
                "Research session %s completed with no findings for "
                "research question IDs: %s",
                session_id,
                questions_without_findings,
            )

            repositories.update_session_status(
                db,
                session_id,
                "failed",
            )
        else:
            repositories.update_session_status(
                db,
                session_id,
                "complete",
            )
    finally:
        db.close()