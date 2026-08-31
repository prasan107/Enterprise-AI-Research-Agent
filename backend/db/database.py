"""
Database engine and session management.

Using SQLite for the 2-day build - it's file-based, requires zero setup,
and persists across restarts by default (the file just sits on disk).
That directly satisfies the brief's "data must persist" requirement
without any infrastructure work.
"""
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from .models import Base

DB_PATH = os.getenv("DATABASE_PATH", "./data/research_agent.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

# check_same_thread=False is required for SQLite when FastAPI's background
# tasks/threadpool access the DB from a different thread than the request handler.
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables if they don't exist yet. Safe to call on every startup."""
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI dependency - yields a session, always closes it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
