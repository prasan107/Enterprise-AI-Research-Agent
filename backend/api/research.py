"""
Research endpoints.

POST /research kicks off the full LangGraph pipeline as a FastAPI
background task and returns immediately with the session id. The
frontend polls GET /research/{session_id} for status, then reads
results from the /findings, /conclusions, /contradictions endpoints
once status == "complete".
"""
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.db.database import get_db
from backend.db import repositories
from backend.research.runner import run_research_pipeline

router = APIRouter(prefix="/research", tags=["research"])


MAX_QUESTION_LENGTH = 2000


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
        raise HTTPException(status_code=400, detail="question must not be empty")

    session = repositories.create_research_session(
        db, question=request.question.strip()
    )

    background_tasks.add_task(
        run_research_pipeline,
        session_id=session.id,
        original_question=session.question,
    )

    return ResearchResponse(session_id=session.id, status=session.status)


@router.get("/{session_id}")
def get_research(session_id: int, db: Session = Depends(get_db)):
    session = repositories.get_research_session(db, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="research session not found")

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
            "session_id": s.id,
            "question": s.question,
            "status": s.status,
            "created_at": s.created_at.isoformat(),
        }
        for s in sessions
    ]


@router.get("/{session_id}/findings")
def get_findings(session_id: int, db: Session = Depends(get_db)):
    session = repositories.get_research_session(db, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="research session not found")

    questions = repositories.get_research_questions_for_session(db, session_id)

    return [
        {
            "research_question_id": rq.id,
            "sub_question": rq.sub_question,
            "dimension": rq.dimension,
            "findings": [
                {
                    "id": f.id,
                    "claim": f.claim,
                    "category": f.category,
                    "confidence": f.confidence,
                    "source_id": f.source_id,
                }
                for f in repositories.get_findings_for_question(db, rq.id)
            ],
        }
        for rq in questions
    ]


@router.get("/{session_id}/conclusions")
def get_conclusions(session_id: int, db: Session = Depends(get_db)):
    session = repositories.get_research_session(db, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="research session not found")

    conclusions = repositories.get_conclusions_for_session(db, session_id)

    return [
        {
            "id": c.id,
            "research_question_id": c.research_question_id,
            "summary": c.summary,
            "contradictions_flagged": c.contradictions_flagged,
        }
        for c in conclusions
    ]


@router.get("/{session_id}/contradictions")
def get_contradictions(session_id: int, db: Session = Depends(get_db)):
    session = repositories.get_research_session(db, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="research session not found")

    result = []
    for rq in repositories.get_research_questions_for_session(db, session_id):
        for rel in repositories.get_contradictions_for_question(db, rq.id):
            result.append({
                "research_question_id": rq.id,
                "relationship_id": rel.id,
                "finding_a_id": rel.finding_a_id,
                "finding_b_id": rel.finding_b_id,
                "explanation": rel.explanation,
            })

    return result