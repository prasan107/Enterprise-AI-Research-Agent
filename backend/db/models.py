"""
SQLAlchemy models for the Enterprise AI Research Agent.

These tables directly implement the Assignment 9 pipeline:
Define Research Questions -> Search Sources -> Collect Information ->
Store Sources -> Extract Findings -> Compare Evidence -> Classify Findings ->
Detect Contradictions -> Generate Conclusions -> Maintain Traceability.
"""
from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Text, Boolean, ForeignKey, DateTime, UniqueConstraint
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def utcnow():
    return datetime.now(timezone.utc)


class ResearchSession(Base):
    """One top-level research question submitted by a user or evaluator."""
    __tablename__ = "research_sessions"

    id = Column(Integer, primary_key=True)
    question = Column(Text, nullable=False)
    status = Column(String, nullable=False, default="planning")  # planning | researching | complete | failed
    created_at = Column(DateTime, default=utcnow)

    research_questions = relationship("ResearchQuestion", back_populates="session", cascade="all, delete-orphan")
    conclusions = relationship("Conclusion", back_populates="session", cascade="all, delete-orphan")


class ResearchQuestion(Base):
    """A sub-question the planner generated for a session (dimension is dynamic, not a fixed enum)."""
    __tablename__ = "research_questions"

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("research_sessions.id"), nullable=False)
    sub_question = Column(Text, nullable=False)
    dimension = Column(String, nullable=True)  # e.g. "productivity", "security" - LLM-assigned
    status = Column(String, nullable=False, default="pending")  # pending | researching | complete
    created_at = Column(DateTime, default=utcnow)

    session = relationship("ResearchSession", back_populates="research_questions")
    findings = relationship("Finding", back_populates="research_question", cascade="all, delete-orphan")


class Source(Base):
    """
    A unique source ever collected. Deliberately NOT scoped to one session -
    this table is the reusable part of the knowledge base.
    """
    __tablename__ = "sources"

    id = Column(Integer, primary_key=True)
    url = Column(String, nullable=False, unique=True)
    title = Column(Text, nullable=True)
    publisher = Column(String, nullable=True)
    published_date = Column(String, nullable=True)  # kept as string - not all sources have clean dates
    retrieved_at = Column(DateTime, default=utcnow)
    raw_content = Column(Text, nullable=True)
    content_hash = Column(String, nullable=True, index=True)

    findings = relationship("Finding", back_populates="source")


class Finding(Base):
    """A discrete, atomic claim extracted from one source, answering one sub-question."""
    __tablename__ = "findings"

    id = Column(Integer, primary_key=True)
    research_question_id = Column(Integer, ForeignKey("research_questions.id"), nullable=False)
    source_id = Column(Integer, ForeignKey("sources.id"), nullable=False)
    claim = Column(Text, nullable=False)
    category = Column(String, nullable=True)  # Benefit | Risk | Adoption | Technology | Regulation | Workforce
    confidence = Column(String, nullable=True)  # High | Medium | Low
    created_at = Column(DateTime, default=utcnow)

    research_question = relationship("ResearchQuestion", back_populates="findings")
    source = relationship("Source", back_populates="findings")


class FindingRelationship(Base):
    """
    Comparison result between two findings on the same sub-question.
    This table IS the "compare evidence" + "detect contradictions" steps.
    """
    __tablename__ = "finding_relationships"

    id = Column(Integer, primary_key=True)
    finding_a_id = Column(Integer, ForeignKey("findings.id"), nullable=False)
    finding_b_id = Column(Integer, ForeignKey("findings.id"), nullable=False)
    relationship_type = Column(String, nullable=False)  # supports | contradicts | partial_overlap | unclear
    explanation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow)

    # explicit foreign_keys required: both columns point to the same table (findings),
    # so SQLAlchemy can't infer which FK belongs to which relationship without this.
    finding_a = relationship(
        "Finding",
        foreign_keys=[finding_a_id],
        backref="relationships_as_a"
    )

    finding_b = relationship(
        "Finding",
        foreign_keys=[finding_b_id],
        backref="relationships_as_b"
    )

    __table_args__ = (
        UniqueConstraint(
            "finding_a_id",
            "finding_b_id",
            name="uq_finding_relationship_pair",
        ),
    )


class Conclusion(Base):
    """The synthesized answer for one sub-question, built from its findings."""
    __tablename__ = "conclusions"

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("research_sessions.id"), nullable=False)
    research_question_id = Column(Integer, ForeignKey("research_questions.id"), nullable=False)
    summary = Column(Text, nullable=False)
    contradictions_flagged = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utcnow)

    session = relationship("ResearchSession", back_populates="conclusions")
    conclusion_findings = relationship("ConclusionFinding", back_populates="conclusion", cascade="all, delete-orphan")


class ConclusionFinding(Base):
    """
    Join table: conclusion -> findings.
    Since findings already link to sources, this row IS the traceability chain:
    conclusion -> finding -> source.
    """
    __tablename__ = "conclusion_findings"

    id = Column(Integer, primary_key=True)
    conclusion_id = Column(Integer, ForeignKey("conclusions.id"), nullable=False)
    finding_id = Column(Integer, ForeignKey("findings.id"), nullable=False)

    conclusion = relationship("Conclusion", back_populates="conclusion_findings")
    finding = relationship("Finding")

    __table_args__ = (UniqueConstraint("conclusion_id", "finding_id", name="uq_conclusion_finding"),)


class PipelineError(Base):
    """
    Non-fatal errors during a research run (bad URL, timeout, extraction failure).
    The pipeline logs here and continues rather than halting the session.
    """
    __tablename__ = "pipeline_errors"

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("research_sessions.id"), nullable=False)
    node = Column(String, nullable=False)  # which LangGraph node raised it
    detail = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow)
