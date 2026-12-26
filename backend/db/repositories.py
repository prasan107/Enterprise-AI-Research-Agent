"""
Thin data-access functions. Deliberately dumb - no business logic here,
just "given a session, do this CRUD operation." Business logic (LLM calls,
graph orchestration) lives in research/ and services/.
"""
from sqlalchemy import or_
from sqlalchemy.orm import Session
from . import models


# ---------- ResearchSession ----------

def create_research_session(db: Session, question: str) -> models.ResearchSession:
    session = models.ResearchSession(question=question, status="planning")
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def get_research_session(db: Session, session_id: int) -> models.ResearchSession | None:
    return db.query(models.ResearchSession).filter(models.ResearchSession.id == session_id).first()


def update_session_status(db: Session, session_id: int, status: str) -> None:
    db.query(models.ResearchSession).filter(models.ResearchSession.id == session_id).update({"status": status})
    db.commit()


def list_research_sessions(db: Session, limit: int = 50) -> list[models.ResearchSession]:
    return (
        db.query(models.ResearchSession)
        .order_by(models.ResearchSession.created_at.desc())
        .limit(limit)
        .all()
    )


# ---------- ResearchQuestion ----------

def create_research_question(db: Session, session_id: int, sub_question: str, dimension: str | None) -> models.ResearchQuestion:
    rq = models.ResearchQuestion(session_id=session_id, sub_question=sub_question, dimension=dimension)
    db.add(rq)
    db.commit()
    db.refresh(rq)
    return rq


def get_research_questions_for_session(db: Session, session_id: int) -> list[models.ResearchQuestion]:
    return db.query(models.ResearchQuestion).filter(models.ResearchQuestion.session_id == session_id).all()


def update_research_question_status(db: Session, rq_id: int, status: str) -> None:
    db.query(models.ResearchQuestion).filter(models.ResearchQuestion.id == rq_id).update({"status": status})
    db.commit()


# ---------- Source ----------

def get_source_by_url(db: Session, url: str) -> models.Source | None:
    return db.query(models.Source).filter(models.Source.url == url).first()


def create_source(db: Session, **kwargs) -> models.Source:
    source = models.Source(**kwargs)
    db.add(source)
    db.commit()
    db.refresh(source)
    return source


def get_source(db: Session, source_id: int) -> models.Source | None:
    return db.query(models.Source).filter(models.Source.id == source_id).first()


# ---------- Finding ----------

def create_finding(db: Session, **kwargs) -> models.Finding:
    finding = models.Finding(**kwargs)
    db.add(finding)
    db.commit()
    db.refresh(finding)
    return finding

def get_finding(db: Session, finding_id: int) -> models.Finding | None:
    return db.query(models.Finding).filter(models.Finding.id == finding_id).first()

def get_findings_for_question(db: Session, research_question_id: int) -> list[models.Finding]:
    return db.query(models.Finding).filter(models.Finding.research_question_id == research_question_id).all()


# ---------- FindingRelationship ----------

def create_finding_relationship(db: Session, **kwargs) -> models.FindingRelationship:
    rel = models.FindingRelationship(**kwargs)
    db.add(rel)
    db.commit()
    db.refresh(rel)
    return rel

def get_relationship_between(
    db: Session,
    finding_id_lo: int,
    finding_id_hi: int,
) -> models.FindingRelationship | None:
    """
    Look up an existing comparison between two findings.
    Finding IDs must be passed in canonical order:
    finding_id_lo < finding_id_hi.
    """
    return (
        db.query(models.FindingRelationship)
        .filter(
            models.FindingRelationship.finding_a_id == finding_id_lo,
            models.FindingRelationship.finding_b_id == finding_id_hi,
        )
        .first()
    )

def get_contradictions_for_question(
    db: Session,
    research_question_id: int,
) -> list[models.FindingRelationship]:

    finding_ids = [
        f.id
        for f in get_findings_for_question(
            db,
            research_question_id,
        )
    ]

    if not finding_ids:
        return []

    return (
        db.query(models.FindingRelationship)
        .filter(
            models.FindingRelationship.relationship_type
            == "contradicts",
            or_(
                models.FindingRelationship.finding_a_id.in_(
                    finding_ids
                ),
                models.FindingRelationship.finding_b_id.in_(
                    finding_ids
                ),
            ),
        )
        .all()
    )

def get_relationships_for_findings(
    db: Session,
    finding_ids: list[int]
) -> list[models.FindingRelationship]:
    """
    Return all relationship types involving any of the supplied findings.

    Used by generate_conclusion_node to provide the LLM with complete
    evidence context, including supports, contradicts, partial_overlap,
    and unclear relationships.
    """
    if not finding_ids:
        return []

    return (
        db.query(models.FindingRelationship)
        .filter(
            or_(
                models.FindingRelationship.finding_a_id.in_(finding_ids),
                models.FindingRelationship.finding_b_id.in_(finding_ids),
            )
        )
        .all()
    )

# ---------- Conclusion ----------

def create_conclusion(db: Session, session_id: int, research_question_id: int,
                       summary: str, contradictions_flagged: bool, finding_ids: list[int]) -> models.Conclusion:
    conclusion = models.Conclusion(
        session_id=session_id,
        research_question_id=research_question_id,
        summary=summary,
        contradictions_flagged=contradictions_flagged,
    )
    db.add(conclusion)
    db.commit()
    db.refresh(conclusion)

    for fid in finding_ids:
        db.add(models.ConclusionFinding(conclusion_id=conclusion.id, finding_id=fid))
    db.commit()
    return conclusion


def get_conclusions_for_session(db: Session, session_id: int) -> list[models.Conclusion]:
    return db.query(models.Conclusion).filter(models.Conclusion.session_id == session_id).all()


# ---------- PipelineError ----------

def log_pipeline_error(db: Session, session_id: int, node: str, detail: str) -> None:
    db.add(models.PipelineError(session_id=session_id, node=node, detail=detail))
    db.commit()


def transition_session_status(
    db: Session,
    session_id: int,
    allowed_statuses: list[str],
    new_status: str,
) -> bool:
    """
    Atomically update a session only when its current status is allowed.

    Returns True if exactly one session was updated.
    """
    updated = (
        db.query(models.ResearchSession)
        .filter(
            models.ResearchSession.id == session_id,
            models.ResearchSession.status.in_(allowed_statuses),
        )
        .update(
            {"status": new_status},
            synchronize_session=False,
        )
    )

    db.commit()
    return updated == 1
