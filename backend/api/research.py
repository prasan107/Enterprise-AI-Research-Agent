
"""
Research endpoints.

POST /research starts the research pipeline as a background task.
GET endpoints expose session status and research results.
POST /research/{session_id}/cancel requests safe cancellation.
"""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.db.database import get_db
from backend.db import repositories
from backend.research.cancellation import cancellation_manager
from backend.research.runner import run_research_pipeline

router = APIRouter(prefix="/research", tags=["research"])

MAX_QUESTION_LENGTH = 2000

ACTIVE_STATUSES = ["planning", "researching"]
TERMINAL_STATUSES = ["complete", "failed", "cancelled"]


class ResearchRequest(BaseModel):
    question: str = Field(max_length=MAX_QUESTION_LENGTH)


class ResearchResponse(BaseModel):
    session_id: int
    status: str


@router.post("", response_model=ResearchResponse)
def start_research(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="question must not be empty",
        )

    session = repositories.create_research_session(
        db,
        question=request.question.strip(),
    )

    # Register before scheduling the background task. This prevents
    # an immediate cancellation request from arriving before registration.
    cancellation_manager.register(session.id)

    background_tasks.add_task(
        run_research_pipeline,
        session_id=session.id,
        original_question=session.question,
    )

    return ResearchResponse(
        session_id=session.id,
        status=session.status,
    )


@router.post("/{session_id}/cancel")
def cancel_research(
    session_id: int,
    db: Session = Depends(get_db),
):
    session = repositories.get_research_session(db, session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="research session not found",
        )

    if session.status in TERMINAL_STATUSES:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot cancel a session with status '{session.status}'",
        )

    if session.status == "cancelling":
        # Make the request idempotent. If the process restarted and
        # the in-memory event disappeared, finalize the abandoned task.
        if not cancellation_manager.request_cancel(session_id):
            repositories.transition_session_status(
                db,
                session_id,
                ["cancelling"],
                "cancelled",
            )
            return {
                "session_id": session_id,
                "status": "cancelled",
                "message": "No active task was found; session marked cancelled.",
            }

        return {
            "session_id": session_id,
            "status": "cancelling",
            "message": "Cancellation has already been requested.",
        }

    transitioned = repositories.transition_session_status(
        db,
        session_id,
        ACTIVE_STATUSES,
        "cancelling",
    )

    if not transitioned:
        # Another operation may have changed the status concurrently.
        db.refresh(session)
        raise HTTPException(
            status_code=409,
            detail=f"Session status changed to '{session.status}'.",
        )

    cancellation_requested = cancellation_manager.request_cancel(
        session_id
    )

    if not cancellation_requested:
        # No in-process task exists, for example after an API restart.
        repositories.transition_session_status(
            db,
            session_id,
            ["cancelling"],
            "cancelled",
        )
        return {
            "session_id": session_id,
            "status": "cancelled",
            "message": "No active task was found; session marked cancelled.",
        }

    return {
        "session_id": session_id,
        "status": "cancelling",
        "message": "Cancellation requested. The pipeline will stop at its next cancellation check.",
    }


@router.get("/{session_id}")
def get_research(
    session_id: int,
    db: Session = Depends(get_db),
):
    session = repositories.get_research_session(db, session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="research session not found",
        )

    return {
        "session_id": session.id,
        "question": session.question,
        "status": session.status,
        "created_at": session.created_at.isoformat(),
    }


@router.get("")
def list_research(db: Session = Depends(get_db)):
    sessions = repositories.list_research_sessions(db)

    return [
        {
            "session_id": session.id,
            "question": session.question,
            "status": session.status,
            "created_at": session.created_at.isoformat(),
        }
        for session in sessions
    ]


@router.get("/{session_id}/findings")
def get_findings(
    session_id: int,
    db: Session = Depends(get_db),
):
    session = repositories.get_research_session(db, session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="research session not found",
        )

    questions = repositories.get_research_questions_for_session(
        db,
        session_id,
    )

    return [
        {
            "research_question_id": question.id,
            "sub_question": question.sub_question,
            "dimension": question.dimension,
            "findings": [
                {
                    "id": finding.id,
                    "claim": finding.claim,
                    "category": finding.category,
                    "confidence": finding.confidence,
                    "source_id": finding.source_id,
                }
                for finding in repositories.get_findings_for_question(
                    db,
                    question.id,
                )
            ],
        }
        for question in questions
    ]


@router.get("/{session_id}/conclusions")
def get_conclusions(
    session_id: int,
    db: Session = Depends(get_db),
):
    session = repositories.get_research_session(db, session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="research session not found",
        )

    conclusions = repositories.get_conclusions_for_session(
        db,
        session_id,
    )

    return [
        {
            "id": conclusion.id,
            "research_question_id": conclusion.research_question_id,
            "summary": conclusion.summary,
            "contradictions_flagged": conclusion.contradictions_flagged,
        }
        for conclusion in conclusions
    ]


@router.get("/{session_id}/contradictions")
def get_contradictions(
    session_id: int,
    db: Session = Depends(get_db),
):
    session = repositories.get_research_session(db, session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="research session not found",
        )

    result = []

    for question in repositories.get_research_questions_for_session(
        db,
        session_id,
    ):
        for relationship in repositories.get_contradictions_for_question(
            db,
            question.id,
        ):
            result.append(
                {
                    "research_question_id": question.id,
                    "relationship_id": relationship.id,
                    "finding_a_id": relationship.finding_a_id,
                    "finding_b_id": relationship.finding_b_id,
                    "explanation": relationship.explanation,
                }
            )

    return result
