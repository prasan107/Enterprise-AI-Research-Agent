
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.db import models, repositories


@pytest.fixture
def test_session_factory(tmp_path):
    db_path = tmp_path / "research_test.db"

    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    models.Base.metadata.create_all(bind=engine)

    TestSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    yield TestSessionLocal

    engine.dispose()


def test_research_session_persists_after_reopening_database_session(
    test_session_factory,
):
    with test_session_factory() as db:
        created = repositories.create_research_session(
            db,
            question="How is AI transforming healthcare?",
        )
        session_id = created.id

    # Reopen the database session and verify persistence.
    with test_session_factory() as db:
        retrieved = repositories.get_research_session(db, session_id)

        assert retrieved is not None
        assert retrieved.question == "How is AI transforming healthcare?"
        assert retrieved.status == "planning"

        repositories.update_session_status(
            db,
            session_id,
            "completed",
        )

    # Verify that the updated status also persists.
    with test_session_factory() as db:
        updated = repositories.get_research_session(db, session_id)

        assert updated is not None
        assert updated.status == "completed"


def test_research_data_relationships_and_traceability(test_session_factory):
    with test_session_factory() as db:
        research_session = repositories.create_research_session(
            db,
            question="How is AI transforming healthcare?",
        )

        question = repositories.create_research_question(
            db,
            session_id=research_session.id,
            sub_question="What are the applications of AI?",
            dimension="technology",
        )

        source = repositories.create_source(
            db,
            url="https://example.com/healthcare-ai",
            title="AI in Healthcare Report",
            publisher="Example Research",
        )

        finding = repositories.create_finding(
            db,
            research_question_id=question.id,
            source_id=source.id,
            claim="AI can support healthcare decision-making.",
            category="technology",
            confidence=0.9,
        )

        conclusion = repositories.create_conclusion(
            db,
            session_id=research_session.id,
            research_question_id=question.id,
            summary="AI supports healthcare decision-making.",
            contradictions_flagged=False,
            finding_ids=[finding.id],
        )

        session_id = research_session.id
        question_id = question.id
        source_id = source.id
        finding_id = finding.id
        conclusion_id = conclusion.id

    # Reopen the database and verify the relationships.
    with test_session_factory() as db:
        questions = repositories.get_research_questions_for_session(
            db,
            session_id,
        )

        assert len(questions) == 1
        assert questions[0].id == question_id
        assert questions[0].session_id == session_id

        findings = repositories.get_findings_for_question(
            db,
            question_id,
        )

        assert len(findings) == 1
        assert findings[0].id == finding_id
        assert findings[0].source_id == source_id
        assert findings[0].research_question_id == question_id

        retrieved_source = repositories.get_source(db, source_id)

        assert retrieved_source is not None
        assert retrieved_source.title == "AI in Healthcare Report"

        conclusions = repositories.get_conclusions_for_session(
            db,
            session_id,
        )

        assert len(conclusions) == 1
        assert conclusions[0].id == conclusion_id
        assert conclusions[0].research_question_id == question_id
        assert len(conclusions[0].conclusion_findings) == 1
        assert conclusions[0].conclusion_findings[0].finding_id == finding_id
