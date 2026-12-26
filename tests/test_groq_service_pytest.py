
from datetime import datetime, timedelta, timezone
from email.utils import formatdate
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.services.groq_service import GroqLLMService


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-api-key")

    instance = GroqLLMService(
        timeout=10,
        max_retries=2,
    )

    # Mock rate limiting so tests never wait.
    instance.rate_limiter.acquire = Mock()

    # Mock the actual Groq SDK request method.
    instance.client.chat.completions.create = Mock()

    return instance


def make_response(content="Test response"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ]
    )


def test_groq_client_has_explicit_retry_and_timeout(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-api-key")

    client_mock = Mock()

    monkeypatch.setattr(
        "backend.services.groq_service.Groq",
        client_mock,
    )

    GroqLLMService(timeout=15)

    assert client_mock.call_args.kwargs["max_retries"] == 0
    assert client_mock.call_args.kwargs["timeout"] == 15


def test_complete_returns_response(service):
    service.client.chat.completions.create.return_value = (
        make_response("  Research result  ")
    )

    result = service.complete("Test prompt")

    assert result == "Research result"

    service.rate_limiter.acquire.assert_called_once()


def test_complete_retries_rate_limit(service, monkeypatch):
    rate_limit_error = Exception("Rate limited")
    rate_limit_error.status_code = 429
    rate_limit_error.response = SimpleNamespace(
        headers={"retry-after": "0"}
    )

    service.client.chat.completions.create.side_effect = [
        rate_limit_error,
        make_response("Recovered"),
    ]

    sleep_mock = Mock()

    monkeypatch.setattr(
        "backend.services.groq_service.time.sleep",
        sleep_mock,
    )

    result = service.complete("Test prompt")

    assert result == "Recovered"

    assert service.client.chat.completions.create.call_count == 2

    sleep_mock.assert_called_once_with(0.0)


def test_complete_does_not_retry_authentication_error(service):
    auth_error = Exception("Invalid API key")
    auth_error.status_code = 401

    service.client.chat.completions.create.side_effect = auth_error

    with pytest.raises(Exception, match="Invalid API key"):
        service.complete("Test prompt")

    assert service.client.chat.completions.create.call_count == 1


def test_complete_stops_after_max_attempts(service, monkeypatch):
    rate_limit_error = Exception("Rate limited")
    rate_limit_error.status_code = 429
    rate_limit_error.response = SimpleNamespace(
        headers={"retry-after": "0"}
    )

    service.client.chat.completions.create.side_effect = [
        rate_limit_error,
        rate_limit_error,
    ]

    monkeypatch.setattr(
        "backend.services.groq_service.time.sleep",
        Mock(),
    )

    with pytest.raises(Exception, match="Rate limited"):
        service.complete("Test prompt")

    assert service.client.chat.completions.create.call_count == 2

    assert service.rate_limiter.acquire.call_count == 2


def test_complete_retries_empty_content_once(service, monkeypatch):
    service.client.chat.completions.create.side_effect = [
        make_response(""),
        make_response("Recovered"),
    ]

    sleep_mock = Mock()

    monkeypatch.setattr(
        "backend.services.groq_service.time.sleep",
        sleep_mock,
    )

    result = service.complete("Test prompt")

    assert result == "Recovered"

    assert service.client.chat.completions.create.call_count == 2

    sleep_mock.assert_called_once_with(1)


def test_retry_after_http_date_is_supported():
    future = datetime.now(timezone.utc) + timedelta(seconds=5)

    error = Exception("Rate limited")
    error.status_code = 429
    error.response = SimpleNamespace(
        headers={
            "retry-after": formatdate(
                future.timestamp(),
                usegmt=True,
            )
        }
    )

    delay = GroqLLMService._get_retry_after(error)

    assert delay is not None
    assert 0 <= delay <= 6
