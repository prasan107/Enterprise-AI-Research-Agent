from types import SimpleNamespace
from unittest.mock import MagicMock

from backend.research import graph
from backend.db import database, repositories


def test_collect_sources_creates_new_source(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(database, "SessionLocal", lambda: db)
    monkeypatch.setattr(
        repositories,
        "get_source_by_url",
        lambda db, url: None,
    )

    create_mock = MagicMock(return_value=SimpleNamespace(id=101))
    monkeypatch.setattr(repositories, "create_source", create_mock)

    result = graph.collect_sources_node({
        "discovered_sources": [
            {
                "url": "https://example.com/article",
                "title": "AI Research",
                "publisher": "Example Publisher",
                "published_date": "2026-12-20",
                "content": "Research content",
                "content_hash": "hash123",
            }
        ]
    })

    assert result["stored_source_ids"] == [101]
    assert result["errors"] == []

    create_mock.assert_called_once_with(
        db,
        url="https://example.com/article",
        title="AI Research",
        publisher="Example Publisher",
        published_date="2026-12-20",
        raw_content="Research content",
        content_hash="hash123",
    )

    db.close.assert_called_once()


def test_collect_sources_reuses_existing_source(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(database, "SessionLocal", lambda: db)
    monkeypatch.setattr(
        repositories,
        "get_source_by_url",
        lambda db, url: SimpleNamespace(id=55),
    )

    create_mock = MagicMock()
    monkeypatch.setattr(repositories, "create_source", create_mock)

    result = graph.collect_sources_node({
        "discovered_sources": [
            {"url": "https://example.com/existing"}
        ]
    })

    assert result["stored_source_ids"] == [55]
    assert result["errors"] == []

    create_mock.assert_not_called()
    db.close.assert_called_once()


def test_collect_sources_skips_missing_url(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(database, "SessionLocal", lambda: db)

    result = graph.collect_sources_node({
        "discovered_sources": [
            {"title": "No URL"},
            {"url": ""},
            {},
        ]
    })

    assert result["stored_source_ids"] == []
    assert len(result["errors"]) == 3

    assert all(
        error["node"] == "collect_sources"
        for error in result["errors"]
    )

    db.close.assert_called_once()


def test_collect_sources_continues_after_storage_failure(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(database, "SessionLocal", lambda: db)
    monkeypatch.setattr(
        repositories,
        "get_source_by_url",
        lambda db, url: None,
    )

    create_mock = MagicMock(
        side_effect=[
            RuntimeError("Database insert failed"),
            SimpleNamespace(id=202),
        ]
    )

    monkeypatch.setattr(repositories, "create_source", create_mock)

    result = graph.collect_sources_node({
        "discovered_sources": [
            {"url": "https://example.com/failure"},
            {"url": "https://example.com/success"},
        ]
    })

    assert result["stored_source_ids"] == [202]

    assert len(result["errors"]) == 1
    assert result["errors"][0]["node"] == "collect_sources"
    assert "Database insert failed" in result["errors"][0]["message"]

    assert create_mock.call_count == 2
    db.close.assert_called_once()


def test_collect_sources_preserves_previous_errors(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(database, "SessionLocal", lambda: db)

    result = graph.collect_sources_node({
        "discovered_sources": [],
        "errors": [
            {
                "node": "search_sources",
                "message": "Previous search warning",
            }
        ],
    })

    assert result["stored_source_ids"] == []
    assert result["errors"] == [
        {
            "node": "search_sources",
            "message": "Previous search warning",
        }
    ]

    db.close.assert_called_once()