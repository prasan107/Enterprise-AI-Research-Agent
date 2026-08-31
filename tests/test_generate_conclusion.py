"""
Isolated test for generate_conclusion_node.

Run:
    python -u tests/test_generate_conclusion.py

This test creates real findings and relationships in SQLite, then calls
generate_conclusion_node, which makes a real AIService/Groq call to
synthesize a conclusion.

It verifies:
1. A conclusion is generated.
2. The conclusion is stored in SQLite.
3. All findings are linked through ConclusionFinding.
4. Contradictions are correctly flagged.
5. The conclusion has full evidence context.
"""

import os
import sys
import time
import json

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
from backend.db.models import Conclusion, ConclusionFinding
from backend.research.graph import generate_conclusion_node


def main():
    print("=" * 70)
    print("TEST: generate_conclusion_node")
    print("=" * 70)

    init_db()
    db = SessionLocal()

    try:
        run_id = int(time.time())

        # ------------------------------------------------------------
        # 1. Create session and research question
        # ------------------------------------------------------------

        session = repositories.create_research_session(
            db,
            question="Does AI coding assistance improve software development?"
        )

        rq = repositories.create_research_question(
            db,
            session_id=session.id,
            sub_question=(
                "Does AI coding assistance improve software development "
                "productivity?"
            ),
            dimension="productivity",
        )

        print()
        print(f"Session ID: {session.id}")
        print(f"Research Question ID: {rq.id}")

        # ------------------------------------------------------------
        # 2. Create three different sources
        # ------------------------------------------------------------

        source_1 = repositories.create_source(
            db,
            url=f"https://example.com/conclusion-source-1-{run_id}",
            title="Productivity Study A",
            raw_content="Study reporting productivity improvements."
        )

        source_2 = repositories.create_source(
            db,
            url=f"https://example.com/conclusion-source-2-{run_id}",
            title="Productivity Study B",
            raw_content="Study reporting development benefits."
        )

        source_3 = repositories.create_source(
            db,
            url=f"https://example.com/conclusion-source-3-{run_id}",
            title="Conflicting Study",
            raw_content="Study reporting mixed or negative results."
        )

        # ------------------------------------------------------------
        # 3. Create findings
        # ------------------------------------------------------------

        finding_1 = repositories.create_finding(
            db,
            research_question_id=rq.id,
            source_id=source_1.id,
            claim=(
                "AI coding assistants can reduce the time required "
                "to complete common software development tasks."
            ),
            category="Benefit",
            confidence="High",
        )

        finding_2 = repositories.create_finding(
            db,
            research_question_id=rq.id,
            source_id=source_2.id,
            claim=(
                "Developers using AI coding assistance may complete "
                "certain programming tasks faster than developers "
                "without AI assistance."
            ),
            category="Benefit",
            confidence="High",
        )

        finding_3 = repositories.create_finding(
            db,
            research_question_id=rq.id,
            source_id=source_3.id,
            claim=(
                "AI coding assistants may increase development time "
                "when developers spend significant effort reviewing "
                "or correcting generated code."
            ),
            category="Risk",
            confidence="Medium",
        )

        finding_ids = [
            finding_1.id,
            finding_2.id,
            finding_3.id,
        ]

        print()
        print("Created findings:")

        for finding in [
            finding_1,
            finding_2,
            finding_3,
        ]:
            print(f"Finding {finding.id}:")
            print(f"  {finding.claim}")

        # ------------------------------------------------------------
        # 4. Create relationships
        # ------------------------------------------------------------

        # Finding 1 and 2 support each other.
        id_lo, id_hi = sorted([
            finding_1.id,
            finding_2.id,
        ])

        repositories.create_finding_relationship(
            db,
            finding_a_id=id_lo,
            finding_b_id=id_hi,
            relationship_type="supports",
            explanation=(
                "Both findings indicate that AI coding assistance "
                "can improve productivity for some programming tasks."
            ),
        )

        # Finding 1 and 3 contradict each other.
        id_lo, id_hi = sorted([
            finding_1.id,
            finding_3.id,
        ])

        repositories.create_finding_relationship(
            db,
            finding_a_id=id_lo,
            finding_b_id=id_hi,
            relationship_type="contradicts",
            explanation=(
                "One finding reports reduced development time, while "
                "the other reports situations where AI assistance can "
                "increase development time."
            ),
        )

        # Finding 2 and 3 partially overlap.
        id_lo, id_hi = sorted([
            finding_2.id,
            finding_3.id,
        ])

        repositories.create_finding_relationship(
            db,
            finding_a_id=id_lo,
            finding_b_id=id_hi,
            relationship_type="partial_overlap",
            explanation=(
                "AI assistance may improve productivity for some tasks "
                "while requiring additional review effort in others."
            ),
        )

        print()
        print("Created relationships:")
        print("  supports")
        print("  contradicts")
        print("  partial_overlap")

        # ------------------------------------------------------------
        # 5. Build state
        # ------------------------------------------------------------

        state = {
            "session_id": session.id,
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

        # ------------------------------------------------------------
        # 6. Run node
        # ------------------------------------------------------------

        print()
        print("Running generate_conclusion_node...")
        print("This makes a real AIService/Groq call.")
        print()

        result = generate_conclusion_node(state)

        print("--- NODE RESULT ---")
        print(
            json.dumps(
                result,
                indent=2,
                default=str,
            )
        )

        # ------------------------------------------------------------
        # 7. Verify result
        # ------------------------------------------------------------

        conclusions = result.get(
            "conclusions",
            []
        )

        errors = result.get(
            "errors",
            []
        )

        conclusion_created = len(conclusions) == 1

        if conclusion_created:
            conclusion_data = conclusions[0]

            conclusion_id = conclusion_data["id"]

            stored_conclusion = (
                db.query(Conclusion)
                .filter(
                    Conclusion.id == conclusion_id
                )
                .first()
            )

            conclusion_stored = (
                stored_conclusion is not None
            )

            contradiction_flag_correct = (
                conclusion_data.get(
                    "contradictions_flagged"
                ) is True
            )

            links = (
                db.query(ConclusionFinding)
                .filter(
                    ConclusionFinding.conclusion_id
                    == conclusion_id
                )
                .all()
            )

            linked_finding_ids = {
                link.finding_id
                for link in links
            }

            all_findings_linked = (
                linked_finding_ids
                == set(finding_ids)
            )

            summary_exists = bool(
                conclusion_data.get(
                    "summary",
                    ""
                ).strip()
            )

        else:
            conclusion_stored = False
            contradiction_flag_correct = False
            all_findings_linked = False
            summary_exists = False

        # ------------------------------------------------------------
        # 8. Final result
        # ------------------------------------------------------------

        print()
        print("=" * 70)

        if (
            conclusion_created
            and conclusion_stored
            and contradiction_flag_correct
            and all_findings_linked
            and summary_exists
            and not errors
        ):
            print("PASS")
            print()
            print(
                "generate_conclusion_node successfully generated "
                "and stored a conclusion."
            )
            print(
                "All findings were linked to the conclusion through "
                "ConclusionFinding."
            )
            print(
                "The stored contradiction was correctly flagged."
            )
            print(
                "The complete traceability chain is working:"
            )
            print(
                "Conclusion -> ConclusionFinding -> Finding -> Source"
            )
        else:
            print("FAIL")
            print()
            print(
                f"Conclusion created: {conclusion_created}"
            )
            print(
                f"Conclusion stored: {conclusion_stored}"
            )
            print(
                f"Contradiction flag correct: "
                f"{contradiction_flag_correct}"
            )
            print(
                f"All findings linked: "
                f"{all_findings_linked}"
            )
            print(
                f"Summary exists: {summary_exists}"
            )
            print(
                f"Errors: {errors}"
            )

        print("=" * 70)

    finally:
        db.close()


if __name__ == "__main__":
    main()