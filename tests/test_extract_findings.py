"""
Isolated test for extract_findings_node.

Run:
    python tests/test_extract_findings.py

This test does NOT go through the full graph. It:
1. Creates a real ResearchSession + ResearchQuestion in SQLite (so
   research_question_id is a genuine foreign key, not a fake one).
2. Creates a real Source row with substantial content (simulating what
   collect_sources_node would have already stored from Tavily).
3. Calls extract_findings_node() directly with a hand-built state dict.
4. Verifies: Finding rows exist in SQLite with the correct
   research_question_id, and the finding is retrievable via ChromaDB
   semantic search afterward.
5. Also tests the failure path: one source with empty content should
   be skipped with a logged error, without stopping extraction from
   the other source.
"""
import time
import sys
import os
import json
import tempfile

# Isolate this test run from the shared ChromaDB collection.
# This ensures semantic retrieval is tested only against findings
# created during this test run.
os.environ["CHROMA_PATH"] = tempfile.mkdtemp(
    prefix="chroma_test_"
)

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from backend.db.database import init_db, SessionLocal
from backend.db import repositories
from backend.research.graph import extract_findings_node
from backend.services.chroma_service import get_chroma_service


REAL_SOURCE_CONTENT = """
Generative AI is reshaping enterprise software development. According to a
2025 industry survey, engineering teams using AI coding assistants reported
completing routine coding tasks up to 35% faster on average, though the
improvement varied significantly by task complexity. Simple boilerplate and
test-writing tasks saw the largest gains, while complex architectural work
saw little measurable change.

Security researchers have flagged a separate concern: in a sample of
AI-assisted commits reviewed across several enterprise codebases, a notable
percentage introduced subtle security vulnerabilities that were not present
in human-written baseline code from the same repositories, particularly
around input validation and dependency management.

Adoption also varies. Large enterprises with dedicated AI tooling budgets
report broader rollout of these assistants than mid-sized companies, who
cite cost, security review overhead, and unclear ROI as barriers to wider
deployment.
"""

EMPTY_SOURCE_CONTENT = ""  # simulates a source where extraction/fetch failed


def main():
    init_db()
    db = SessionLocal()

    try:
        # 1. Real session + research question
        session = repositories.create_research_session(
            db, question="How is Generative AI transforming enterprise software development?"
        )
        rq = repositories.create_research_question(
            db,
            session_id=session.id,
            sub_question="What measurable productivity improvements have organizations reported from GenAI in enterprise software development?",
            dimension="productivity",
        )

        # 2. Two sources: one with real content, one deliberately empty
        #    (to test the failure-path-continues behavior)
        # Use a fresh timestamp-based URL each run so the unique constraint
        # on Source.url (which is working correctly and should NOT be
        # weakened) doesn't collide when this test is re-run.
        run_id = int(time.time())

        good_source = repositories.create_source(
            db,
            url=f"https://example.com/genai-productivity-study-{run_id}",
            title="GenAI Productivity Study",
            publisher="Test Publisher",
            raw_content=REAL_SOURCE_CONTENT,
        )
        empty_source = repositories.create_source(
            db,
            url=f"https://example.com/broken-fetch-{run_id}",
            title="Broken Fetch Example",
            publisher="Test Publisher",
            raw_content=EMPTY_SOURCE_CONTENT,
        )

        print(f"Session id: {session.id}")
        print(f"Research question id: {rq.id}")
        print(f"Good source id: {good_source.id}")
        print(f"Empty source id: {empty_source.id}")
        print()

        # 3. Hand-built state, matching what the graph would produce
        #    at this point in the pipeline
        state = {
            "session_id": session.id,
            "research_questions": [
                {"id": rq.id, "sub_question": rq.sub_question, "dimension": rq.dimension}
            ],
            "current_question_index": 0,
            "stored_source_ids": [good_source.id, empty_source.id],
            "errors": [],
        }

        print("Running extract_findings_node...")
        result = extract_findings_node(state)

        print()
        print("--- Result ---")
        print(json.dumps(result, indent=2))

        # 4. Verify against SQLite directly
        print()
        print("--- Verifying Finding rows in SQLite ---")
        stored_findings = repositories.get_findings_for_question(db, rq.id)
        print(f"Findings in SQLite for research_question_id={rq.id}: {len(stored_findings)}")
        for f in stored_findings:
            print(f"  id={f.id} source_id={f.source_id} category={f.category} confidence={f.confidence}")
            print(f"    claim: {f.claim}")

        # 5. Verify against ChromaDB
        print()
        print("--- Verifying ChromaDB semantic retrieval ---")
        chroma = get_chroma_service()
        similar = chroma.search_similar_findings(
            "How does GenAI affect developer productivity?", similarity_threshold=0.3
        )
        matched_ids = {r["finding_id"] for r in similar}
        stored_ids = {f.id for f in stored_findings}
        overlap = matched_ids & stored_ids
        print(f"ChromaDB returned {len(similar)} results; overlap with this run's findings: {len(overlap)}")

        # 6. Verdict
        print()
        empty_source_errors = [e for e in result["errors"] if str(empty_source.id) in str(e) or "no content" in e["message"]]
        if stored_findings and len(overlap) > 0 and empty_source_errors:
            print("PASS: findings stored with correct research_question_id, retrievable via ChromaDB, "
                  "and the empty source was skipped with a logged error rather than halting the node.")
        elif stored_findings and len(overlap) > 0:
            print("PARTIAL PASS: findings stored and retrievable, but check whether the empty-source "
                  "error was logged as expected (see errors list above).")
        else:
            print("FAIL: check output above - findings missing or not retrievable via ChromaDB.")

    finally:
        db.close()


if __name__ == "__main__":
    main()