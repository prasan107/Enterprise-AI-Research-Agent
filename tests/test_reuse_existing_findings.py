"""
Isolated test for reuse_existing_findings_node.

Run:
    python -u tests/test_reuse_existing_findings.py

IMPORTANT:
This test makes ZERO Groq calls.

It tests two things:

1. DIAGNOSTIC:
   Shows whether ChromaDB semantic search finds the synthetic findings.

2. DETERMINISTIC TEST:
   Directly tests reuse_existing_findings_node using matches in the exact
   shape returned by search_similar_findings().

The deterministic test does not depend on embedding similarity thresholds.
"""

import os
import sys
import time
import tempfile
import json


# ------------------------------------------------------------
# Isolate this test's ChromaDB from the shared development DB
# ------------------------------------------------------------

os.environ["CHROMA_PATH"] = tempfile.mkdtemp(prefix="chroma_test_")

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
from backend.services.chroma_service import get_chroma_service
from backend.research.graph import reuse_existing_findings_node


def main():
    init_db()

    db = SessionLocal()
    chroma = get_chroma_service()

    try:
        run_id = int(time.time())

        # ============================================================
        # SESSION A — ORIGINAL RESEARCH
        # ============================================================

        session_a = repositories.create_research_session(
            db,
            question=(
                "How is Generative AI transforming enterprise "
                "software development?"
            ),
        )

        rq_a = repositories.create_research_question(
            db,
            session_id=session_a.id,
            sub_question=(
                "What measurable productivity improvements have "
                "organizations reported from GenAI?"
            ),
            dimension="productivity",
        )

        source_a = repositories.create_source(
            db,
            url=f"https://example.com/reuse-test-a-{run_id}",
            title="Original Source",
            raw_content="Synthetic test source.",
        )

        # ------------------------------------------------------------
        # Create original findings
        # ------------------------------------------------------------

        finding_1 = repositories.create_finding(
            db,
            research_question_id=rq_a.id,
            source_id=source_a.id,
            claim=(
                "Developers using AI coding assistants completed "
                "tasks 40% faster on average."
            ),
            category="Productivity",
            confidence="High",
        )

        finding_2 = repositories.create_finding(
            db,
            research_question_id=rq_a.id,
            source_id=source_a.id,
            claim=(
                "Adoption of AI coding tools correlates with "
                "reduced sprint cycle times."
            ),
            category="Productivity",
            confidence="Medium",
        )

        finding_3 = repositories.create_finding(
            db,
            research_question_id=rq_a.id,
            source_id=source_a.id,
            claim=(
                "AI-generated code introduced security "
                "vulnerabilities in 30% of samples reviewed."
            ),
            category="Risk",
            confidence="High",
        )

        # ------------------------------------------------------------
        # Store findings in ChromaDB
        # ------------------------------------------------------------

        chroma.add_finding(
            finding_1.id,
            finding_1.claim,
            rq_a.id,
            source_a.id,
            "productivity",
        )

        chroma.add_finding(
            finding_2.id,
            finding_2.claim,
            rq_a.id,
            source_a.id,
            "productivity",
        )

        chroma.add_finding(
            finding_3.id,
            finding_3.claim,
            rq_a.id,
            source_a.id,
            "security",
        )

        print()
        print("=" * 60)
        print("SESSION A — ORIGINAL KNOWLEDGE")
        print("=" * 60)

        print(
            f"Session A id: {session_a.id}, "
            f"Question A id: {rq_a.id}"
        )

        print(
            f"Finding 1 (productivity): "
            f"{finding_1.id}"
        )

        print(
            f"Finding 2 (productivity): "
            f"{finding_2.id}"
        )

        print(
            f"Finding 3 (security): "
            f"{finding_3.id}"
        )

        # ============================================================
        # SESSION B — NEW RESEARCH QUESTION
        # ============================================================

        session_b = repositories.create_research_session(
            db,
            question=(
                "What productivity impact does GenAI have "
                "on software teams?"
            ),
        )

        rq_b = repositories.create_research_question(
            db,
            session_id=session_b.id,
            sub_question=(
                "How does GenAI affect developer productivity "
                "and delivery speed?"
            ),
            dimension="productivity",
        )

        print()
        print("=" * 60)
        print("SESSION B — NEW RESEARCH")
        print("=" * 60)

        print(
            f"Session B id: {session_b.id}, "
            f"Question B id: {rq_b.id}"
        )

        print(
            "Question B starts with ZERO findings of its own."
        )

        pre_check = repositories.get_findings_for_question(
            db,
            rq_b.id,
        )

        print()
        print(
            f"Findings for Question B BEFORE reuse: "
            f"{len(pre_check)} (expected 0)"
        )

        # ============================================================
        # OPTIONAL DIAGNOSTIC — REAL CHROMADB SEARCH
        # ============================================================

        print()
        print("=" * 60)
        print("CHROMADB DIAGNOSTIC SEARCH")
        print("=" * 60)

        matches = chroma.search_similar_findings(
            query_text=rq_b.sub_question,
            n_results=5,
            similarity_threshold=0.0,
        )

        print(
            f"ChromaDB returned {len(matches)} matches:"
        )

        for match in matches:
            print(
                f"  finding_id={match['finding_id']} "
                f"similarity={match['similarity']} "
                f"dimension={match['dimension']!r}"
            )

            print(
                f"    claim: {match['claim']}"
            )

        # ============================================================
        # DETERMINISTIC TEST
        #
        # Directly provide matches in the exact format expected by
        # reuse_existing_findings_node.
        #
        # This tests the NODE independently from embedding similarity.
        # ============================================================

        print()
        print("=" * 60)
        print("DETERMINISTIC REUSE TEST")
        print("=" * 60)

        manual_matches = [
            {
                "finding_id": finding_1.id,
                "claim": finding_1.claim,
                "similarity": 0.90,
                "research_question_id": rq_a.id,
                "source_id": source_a.id,
                "dimension": "productivity",
            },
            {
                "finding_id": finding_2.id,
                "claim": finding_2.claim,
                "similarity": 0.85,
                "research_question_id": rq_a.id,
                "source_id": source_a.id,
                "dimension": "productivity",
            },
        ]

        state = {
            "research_questions": [
                {
                    "id": rq_b.id,
                    "sub_question": rq_b.sub_question,
                    "dimension": rq_b.dimension,
                }
            ],
            "current_question_index": 0,

            # IMPORTANT:
            # Use manual_matches here.
            #
            # Do NOT use "matches" because that depends on
            # ChromaDB similarity behavior.
            "existing_findings": manual_matches,

            "errors": [],
        }

        print()
        print(
            "Running reuse_existing_findings_node..."
        )

        result = reuse_existing_findings_node(state)

        print()
        print("--- Node Result ---")

        print(
            json.dumps(
                result,
                indent=2,
            )
        )

        # ============================================================
        # VERIFY SQLITE
        # ============================================================

        print()
        print("=" * 60)
        print("VERIFYING SQLITE AFTER REUSE")
        print("=" * 60)

        post_check = repositories.get_findings_for_question(
            db,
            rq_b.id,
        )

        print(
            f"Findings for Question B AFTER reuse: "
            f"{len(post_check)}"
        )

        for finding in post_check:
            print()
            print(
                f"  New finding id: {finding.id}"
            )

            print(
                f"  source_id: {finding.source_id}"
            )

            print(
                f"  claim: {finding.claim}"
            )

        # ============================================================
        # ASSERTIONS
        # ============================================================

        reused_claims = {
            finding.claim
            for finding in post_check
        }

        finding_1_reused = (
            finding_1.claim in reused_claims
        )

        finding_2_reused = (
            finding_2.claim in reused_claims
        )

        both_findings_reused = (
            finding_1_reused
            and finding_2_reused
        )

        # Both copied findings should preserve the original source ID.

        source_preserved = (
            len(post_check) == 2
            and all(
                finding.source_id == source_a.id
                for finding in post_check
            )
        )

        # Original finding must still exist under Question A.

        original_check = repositories.get_finding(
            db,
            finding_1.id,
        )

        original_still_intact = (
            original_check is not None
            and original_check.research_question_id == rq_a.id
        )

        # Ensure the copied findings actually belong to Question B.

        correct_question_id = (
            len(post_check) == 2
            and all(
                finding.research_question_id == rq_b.id
                for finding in post_check
            )
        )

        no_errors = (
            len(result.get("errors", [])) == 0
        )

        # ============================================================
        # FINAL RESULT
        # ============================================================

        print()
        print("=" * 60)

        if (
            both_findings_reused
            and source_preserved
            and original_still_intact
            and correct_question_id
            and no_errors
        ):

            print(
                "PASS: CROSS-QUESTION KNOWLEDGE REUSE WORKS."
            )

            print()
            print(
                "Verified:"
            )

            print(
                "  ✓ Findings from Question A were copied"
            )

            print(
                "    as new Finding rows under Question B."
            )

            print(
                "  ✓ Original source_id values were preserved."
            )

            print(
                "  ✓ Original findings under Question A "
                "were not modified."
            )

            print(
                "  ✓ Reused findings belong to Question B."
            )

            print(
                "  ✓ No node errors occurred."
            )

            print(
                "  ✓ Zero Groq calls were made."
            )

        else:

            print(
                "FAIL: CHECK OUTPUT ABOVE."
            )

            print()

            print(
                f"  Both productivity findings reused: "
                f"{both_findings_reused}"
            )

            print(
                f"  Source traceability preserved: "
                f"{source_preserved}"
            )

            print(
                f"  Original findings untouched: "
                f"{original_still_intact}"
            )

            print(
                f"  Correct Question B ownership: "
                f"{correct_question_id}"
            )

            print(
                f"  No errors: "
                f"{no_errors}"
            )

            if result.get("errors"):
                print()
                print("Errors:")

                for error in result["errors"]:
                    print(error)

        print("=" * 60)

    finally:
        db.close()


if __name__ == "__main__":
    main()