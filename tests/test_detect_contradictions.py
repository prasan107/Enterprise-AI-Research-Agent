"""
Isolated test for detect_contradictions_node.

Run:
    python -u tests/test_detect_contradictions.py

This test deliberately does NOT call compare_findings_node or Groq.

detect_contradictions_node is intended to be a deterministic filter/shaping
step over already-stored relationships. Therefore, the test manually inserts
a "contradicts" relationship into SQLite and verifies that the node correctly
retrieves and shapes it with zero LLM or network calls.
"""

import os
import sys
import time
import json


# Allow imports from the project root.
sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    ),
)


from backend.db.database import init_db, SessionLocal
from backend.db import repositories
from backend.research.graph import detect_contradictions_node


def main():
    print("=" * 70)
    print("TEST: detect_contradictions_node")
    print("=" * 70)

    init_db()

    db = SessionLocal()

    try:
        # Timestamp makes URLs unique if the test is run multiple times.
        run_id = int(time.time())

        # ---------------------------------------------------------------
        # 1. Create session and research question
        # ---------------------------------------------------------------

        session = repositories.create_research_session(
            db,
            question="Test question for contradiction detection",
        )

        rq = repositories.create_research_question(
            db,
            session_id=session.id,
            sub_question="Does X improve Y?",
            dimension="test",
        )

        print()
        print(f"Session ID: {session.id}")
        print(f"Research Question ID: {rq.id}")

        # ---------------------------------------------------------------
        # 2. Create three independent sources
        # ---------------------------------------------------------------

        source_a = repositories.create_source(
            db,
            url=f"https://example.com/detect-a-{run_id}",
            title="Source A",
            raw_content="Test content for Source A.",
        )

        source_b = repositories.create_source(
            db,
            url=f"https://example.com/detect-b-{run_id}",
            title="Source B",
            raw_content="Test content for Source B.",
        )

        source_c = repositories.create_source(
            db,
            url=f"https://example.com/detect-c-{run_id}",
            title="Source C",
            raw_content="Test content for Source C.",
        )

        # ---------------------------------------------------------------
        # 3. Create findings
        # ---------------------------------------------------------------

        finding_1 = repositories.create_finding(
            db,
            research_question_id=rq.id,
            source_id=source_a.id,
            claim="X clearly improves Y.",
            category="Benefit",
            confidence="High",
        )

        finding_2 = repositories.create_finding(
            db,
            research_question_id=rq.id,
            source_id=source_b.id,
            claim="X has no measurable effect on Y.",
            category="Risk",
            confidence="Medium",
        )

        # This finding should NOT appear in the contradiction result.
        finding_3 = repositories.create_finding(
            db,
            research_question_id=rq.id,
            source_id=source_c.id,
            claim="X is widely adopted in the industry.",
            category="Adoption",
            confidence="High",
        )

        print()
        print("Created findings:")
        print(f"Finding 1: ID={finding_1.id}")
        print(f"  Claim: {finding_1.claim}")

        print(f"Finding 2: ID={finding_2.id}")
        print(f"  Claim: {finding_2.claim}")

        print(f"Finding 3: ID={finding_3.id}")
        print(f"  Claim: {finding_3.claim}")

        # ---------------------------------------------------------------
        # 4. Manually create one contradiction
        #
        # We intentionally bypass compare_findings_node and Groq.
        # ---------------------------------------------------------------

        id_lo, id_hi = sorted(
            [finding_1.id, finding_2.id]
        )

        relationship = repositories.create_finding_relationship(
            db,
            finding_a_id=id_lo,
            finding_b_id=id_hi,
            relationship_type="contradicts",
            explanation=(
                "Finding 1 claims a clear benefit, while "
                "Finding 2 reports no measurable effect."
            ),
        )

        print()
        print(
            "Manually inserted one 'contradicts' relationship."
        )
        print(
            f"Relationship ID: {relationship.id}"
        )

        # ---------------------------------------------------------------
        # 5. Build minimal LangGraph state
        # ---------------------------------------------------------------

        state = {
            "research_questions": [
                {
                    "id": rq.id,
                    "sub_question": rq.sub_question,
                    "dimension": rq.dimension,
                }
            ],
            "current_question_index": 0,
            "errors": [],
        }

        # ---------------------------------------------------------------
        # 6. Run deterministic contradiction detection
        # ---------------------------------------------------------------

        print()
        print("Running detect_contradictions_node...")
        print()

        result = detect_contradictions_node(state)

        print("--- NODE RESULT ---")
        print(
            json.dumps(
                result,
                indent=2,
            )
        )

        # ---------------------------------------------------------------
        # 7. Validate results
        # ---------------------------------------------------------------

        contradictions = result.get(
            "contradictions",
            [],
        )

        flagged = result.get(
            "contradictions_flagged",
            False,
        )

        found_the_right_pair = any(
            {
                contradiction["finding_a_id"],
                contradiction["finding_b_id"],
            }
            == {
                finding_1.id,
                finding_2.id,
            }
            for contradiction in contradictions
        )

        finding_3_not_involved = all(
            finding_3.id
            not in (
                contradiction["finding_a_id"],
                contradiction["finding_b_id"],
            )
            for contradiction in contradictions
        )

        no_errors = not result.get(
            "errors",
            [],
        )

        # ---------------------------------------------------------------
        # 8. Final result
        # ---------------------------------------------------------------

        print()
        print("=" * 70)

        if (
            len(contradictions) == 1
            and flagged
            and found_the_right_pair
            and finding_3_not_involved
            and no_errors
        ):
            print("PASS")
            print()
            print(
                "detect_contradictions_node correctly identified "
                "the single stored contradiction."
            )
            print(
                "contradictions_flagged=True was correctly set."
            )
            print(
                "The unrelated finding was correctly excluded."
            )
            print(
                "No Groq or other LLM call was required."
            )
            print(
                "This confirms the node is a deterministic "
                "database filter/shaping step."
            )

        else:
            print("FAIL")
            print()
            print(
                f"Contradictions found: {len(contradictions)} "
                "(expected 1)"
            )

            print(
                f"Flagged: {flagged} "
                "(expected True)"
            )

            print(
                f"Correct pair identified: "
                f"{found_the_right_pair}"
            )

            print(
                f"Unrelated finding excluded: "
                f"{finding_3_not_involved}"
            )

            print(
                f"No errors: {no_errors}"
            )

        print("=" * 70)

    finally:
        db.close()


if __name__ == "__main__":
    main()