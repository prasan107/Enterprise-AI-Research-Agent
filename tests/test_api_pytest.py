
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.api import research


@pytest.fixture
def client(monkeypatch):
    # Prevent startup from initializing the real SQLite database.
    monkeypatch.setattr(main, "init_db", lambda: None)

    # Supply a harmless database dependency for API requests.
    def override_get_db():
        yield object()

    main.app.dependency_overrides[research.get_db] = override_get_db

    with TestClient(main.app) as test_client:
        yield test_client

    main.app.dependency_overrides.clear()


def test_health_endpoint_returns_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_start_research_creates_session(client, monkeypatch):
    fake_session = SimpleNamespace(
        id=123,
        question="What is retrieval augmented generation?",
        status="pending",
    )

    create_session_mock = Mock(return_value=fake_session)
    pipeline_mock = Mock()

    monkeypatch.setattr(
        research.repositories,
        "create_research_session",
        create_session_mock,
    )
    monkeypatch.setattr(
        research,
        "run_research_pipeline",
        pipeline_mock,
    )

    response = client.post(
        "/research",
        json={"question": "  What is retrieval augmented generation?  "},
    )

    assert response.status_code == 200
    assert response.json() == {
        "session_id": 123,
        "status": "pending",
    }

    create_session_mock.assert_called_once()
    assert create_session_mock.call_args.kwargs["question"] == (
        "What is retrieval augmented generation?"
    )

    pipeline_mock.assert_called_once_with(
        session_id=123,
        original_question="What is retrieval augmented generation?",
    )


def test_start_research_rejects_empty_question(client, monkeypatch):
    create_session_mock = Mock()

    monkeypatch.setattr(
        research.repositories,
        "create_research_session",
        create_session_mock,
    )

    response = client.post(
        "/research",
        json={"question": "   "},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "question must not be empty"

    create_session_mock.assert_not_called()


def test_get_research_returns_404_for_missing_session(
    client,
    monkeypatch,
):
    get_session_mock = Mock(return_value=None)

    monkeypatch.setattr(
        research.repositories,
        "get_research_session",
        get_session_mock,
    )

    response = client.get("/research/999999")

    assert response.status_code == 404
    assert response.json()["detail"] == "research session not found"

    get_session_mock.assert_called_once()


def test_start_research_rejects_overlong_question(client, monkeypatch):
    create_session_mock = Mock()

    monkeypatch.setattr(
        research.repositories,
        "create_research_session",
        create_session_mock,
    )

    response = client.post(
        "/research",
        json={"question": "x" * 2001},
    )

    assert response.status_code == 422
    create_session_mock.assert_not_called()
