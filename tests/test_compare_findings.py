"""
Isolated test for compare_findings_node.

Run:
    python -u tests/test_compare_findings.py

This test does NOT go through the full LangGraph. It:

1. Creates a real ResearchSession and ResearchQuestion in SQLite.
2. Creates multiple Sources and 6 Findings.
3. Uses findings from different sources, including a deliberately
   conflicting claim.
4. Runs compare_findings_node() and verifies relationships are stored.
5. Verifies canonical ordering: finding_a_id < finding_b_id.
6. Runs the node again and verifies existing relationships are reused.
7. Adds a new finding after the first runs and verifies that reused
   relationships do not consume the comparison budget, allowing new
   pairs to be reached.
8. Verifies no duplicate relationship rows are created.
"""

import os
import sys
import time
import json

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    ),
)

from backend.db.database import init_db, SessionLocal
from backend.db import repositories
from backend.db.models import FindingRelationship
from backend.research.graph import compare_findings_node


def print_relationships(label, result):
    """Print comparison results in a readable format."""
    print()
    print(f"--- {label} ---")

    relationships = result.get("relationships", [])

    print(f"Relationships returned: {len(relationships)}")

    for rel in relationships:
        print(
            f"  {rel['finding_a_id']} <-> "
            f"{rel['finding_b_id']} | "
            f"{rel['relationship']} | "
            f"reused={rel['reused']}"
        )

        if rel.get("explanation"):
            print(f"    explanation: {rel['explanation']}")

    if result.get("errors"):
        print()
        print("Errors:")
        for error in result["errors"]:
            print(f"  {error}")


def main():
    init_db()
    db = SessionLocal()

    try:
        # Fresh URLs every run, so this test can be re-run without
        # colliding with sources.url's unique constraint.
        run_id = int(time.time())

        # ---------------------------------------------------------
        # 1. Create a real session and research question
        # ---------------------------------------------------------

        session = repositories.create_research_session(
            db,
            question=(
                "How do AI coding assistants affect "
                "enterprise software development?"
            ),
        )

        rq = repositories.create_research_question(
            db,
            session_id=session.id,
            sub_question=(
                "What effect do AI coding assistants have "
                "on developer productivity?"
            ),
            dimension="productivity",
        )

        print(f"Session id: {session.id}")
        print(f"Research question id: {rq.id}")

        # ---------------------------------------------------------
        # 2. Create multiple sources
        # ---------------------------------------------------------

        source_1 = repositories.create_source(
            db,
            url=f"https://example.com/compare-source-1-{run_id}",
            title="AI Productivity Study One",
            publisher="Test Publisher One",
            raw_content="Test source content one.",
        )

        source_2 = repositories.create_source(
            db,
            url=f"https://example.com/compare-source-2-{run_id}",
            title="AI Productivity Study Two",
            publisher="Test Publisher Two",
            raw_content="Test source content two.",
        )

        source_3 = repositories.create_source(
            db,
            url=f"https://example.com/compare-source-3-{run_id}",
            title="AI Productivity Study Three",
            publisher="Test Publisher Three",
            raw_content="Test source content three.",
        )

        print(f"Source 1 id: {source_1.id}")
        print(f"Source 2 id: {source_2.id}")
        print(f"Source 3 id: {source_3.id}")

        # ---------------------------------------------------------
        # 3. Create 6 findings
        #
        # 6 findings = 15 possible pairs.
        # This lets us test MAX_COMPARISONS_PER_QUESTION = 6.
        # ---------------------------------------------------------

        findings = []

        findings.append(
            repositories.create_finding(
                db,
                research_question_id=rq.id,
                source_id=source_1.id,
                claim=(
                    "AI coding assistants improve developer "
                    "productivity for routine coding tasks."
                ),
                category="Productivity",
                confidence="High",
            )
        )

        findings.append(
            repositories.create_finding(
                db,
                research_question_id=rq.id,
                source_id=source_1.id,
                claim=(
                    "Developers can complete repetitive coding "
                    "tasks faster with AI assistance."
                ),
                category="Productivity",
                confidence="High",
            )
        )

        findings.append(
            repositories.create_finding(
                db,
                research_question_id=rq.id,
                source_id=source_2.id,
                claim=(
                    "AI coding assistants can increase developer "
                    "productivity by reducing time spent on boilerplate."
                ),
                category="Productivity",
                confidence="High",
            )
        )

        findings.append(
            repositories.create_finding(
                db,
                research_question_id=rq.id,
                source_id=source_2.id,
                claim=(
                    "Complex architectural software work shows "
                    "little measurable productivity improvement "
                    "from AI coding assistants."
                ),
                category="Productivity",
                confidence="Medium",
            )
        )

        findings.append(
            repositories.create_finding(
                db,
                research_question_id=rq.id,
                source_id=source_3.id,
                claim=(
                    "AI coding assistants can reduce development "
                    "time for standard implementation tasks."
                ),
                category="Productivity",
                confidence="Medium",
            )
        )

        findings.append(
            repositories.create_finding(
                db,
                research_question_id=rq.id,
                source_id=source_3.id,
                claim=(
                    "AI coding assistants do not improve developer "
                    "productivity and may increase development time."
                ),
                category="Productivity",
                confidence="Medium",
            )
        )

        print()
        print("--- Created Findings ---")

        for finding in findings:
            print(
                f"  Finding id={finding.id} "
                f"source_id={finding.source_id}"
            )
            print(f"    {finding.claim}")

        # ---------------------------------------------------------
        # 4. Build state
        # ---------------------------------------------------------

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

        # ---------------------------------------------------------
        # 5. FIRST RUN
        #
        # Should create up to 6 NEW comparisons.
        # ---------------------------------------------------------

        print()
        print("=" * 60)
        print("FIRST RUN")
        print("=" * 60)

        first_result = compare_findings_node(state)

        print_relationships(
            "First Run Result",
            first_result,
        )

        first_relationships = first_result.get("relationships", [])
        first_new = [r for r in first_relationships if not r["reused"]]

        # ---------------------------------------------------------
        # 6. Verify relationships stored in SQLite
        # ---------------------------------------------------------

        stored_findings = repositories.get_findings_for_question(db, rq.id)
        finding_ids = {f.id for f in stored_findings}

        all_relationships = db.query(FindingRelationship).all()

        question_relationships = [
            rel
            for rel in all_relationships
            if (rel.finding_a_id in finding_ids or rel.finding_b_id in finding_ids)
        ]

        print()
        print("--- SQLite Verification After First Run ---")
        print(f"Relationship rows involving this question: {len(question_relationships)}")

        canonical_ordering_ok = all(
            rel.finding_a_id < rel.finding_b_id for rel in question_relationships
        )

        print(f"Canonical ordering (finding_a_id < finding_b_id): {canonical_ordering_ok}")

        # ---------------------------------------------------------
        # 7. SECOND RUN
        #
        # Run 1's pairs must be reused. Run 2 MAY also reach and
        # create NEW comparisons for pairs run 1 never got to (that's
        # correct behavior given the cap - not a failure condition).
        # ---------------------------------------------------------

        print()
        print("=" * 60)
        print("SECOND RUN - REUSE CHECK")
        print("=" * 60)

        relationship_count_before_second = len(question_relationships)

        second_result = compare_findings_node(state)

        print_relationships("Second Run Result", second_result)

        all_relationships_after_second = db.query(FindingRelationship).all()

        question_relationships_after_second = [
            rel
            for rel in all_relationships_after_second
            if (rel.finding_a_id in finding_ids or rel.finding_b_id in finding_ids)
        ]

        relationship_count_after_second = len(question_relationships_after_second)

        second_relationships = second_result.get("relationships", [])
        reused_on_second_run = [r for r in second_relationships if r["reused"]]
        new_on_second_run = [r for r in second_relationships if not r["reused"]]

        no_duplicates_after_second = (
            relationship_count_after_second
            == relationship_count_before_second + len(new_on_second_run)
        )

        # THE REAL INVARIANT: every pair created in run 1 must show up
        # as reused in run 2. Run 2 creating ADDITIONAL new comparisons
        # for pairs run 1 never reached is correct, not a failure -
        # we deliberately do NOT assert new_on_second_run == 0.
        run1_new_pairs = {
            (r["finding_a_id"], r["finding_b_id"]) for r in first_relationships if not r["reused"]
        }
        run2_reused_pairs = {
            (r["finding_a_id"], r["finding_b_id"]) for r in second_relationships if r["reused"]
        }

        second_run_reuse_ok = (
            run1_new_pairs.issubset(run2_reused_pairs)
            and no_duplicates_after_second
        )

        print()
        print(f"Relationship count before second run: {relationship_count_before_second}")
        print(f"Relationship count after second run: {relationship_count_after_second}")
        print(f"Reused relationships: {len(reused_on_second_run)}")
        print(f"New relationships (pairs run 1 hadn't reached yet): {len(new_on_second_run)}")
        print(f"No duplicate rows created: {no_duplicates_after_second}")
        print(
            f"All of run 1's {len(run1_new_pairs)} pairs correctly reused in run 2: "
            f"{run1_new_pairs.issubset(run2_reused_pairs)}"
        )

        # ---------------------------------------------------------
        # 8. CAP + REUSE BUG TEST
        #
        # Add one new finding AFTER existing comparisons.
        # The node must scan past already-reused relationships and
        # reach new pairs. Reused pairs must NOT consume the budget.
        # ---------------------------------------------------------

        print()
        print("=" * 60)
        print("THIRD RUN - CAP + REUSE TEST")
        print("=" * 60)

        source_4 = repositories.create_source(
            db,
            url=f"https://example.com/compare-source-4-{run_id}",
            title="AI Productivity Study Four",
            publisher="Test Publisher Four",
            raw_content="Test source content four.",
        )

        new_finding = repositories.create_finding(
            db,
            research_question_id=rq.id,
            source_id=source_4.id,
            claim=(
                "Independent analysis found that AI coding "
                "assistants significantly improve productivity "
                "for routine development tasks."
            ),
            category="Productivity",
            confidence="High",
        )

        print(f"Added new finding id={new_finding.id}")

        all_findings_after_add = repositories.get_findings_for_question(db, rq.id)
        all_finding_ids_after_add = {f.id for f in all_findings_after_add}

        third_result = compare_findings_node(state)

        print_relationships("Third Run Result", third_result)

        third_relationships = third_result.get("relationships", [])

        new_pairs_with_new_finding = [
            r
            for r in third_relationships
            if (r["finding_a_id"] == new_finding.id or r["finding_b_id"] == new_finding.id)
        ]

        new_comparisons_third_run = [r for r in third_relationships if not r["reused"]]

        print()
        print(f"Relationships involving new finding: {len(new_pairs_with_new_finding)}")
        print(f"New LLM comparisons on third run: {len(new_comparisons_third_run)}")

        # ---------------------------------------------------------
        # 9. Final duplicate verification
        # ---------------------------------------------------------

        all_relationships_final = db.query(FindingRelationship).all()

        final_question_relationships = [
            rel
            for rel in all_relationships_final
            if (
                rel.finding_a_id in all_finding_ids_after_add
                or rel.finding_b_id in all_finding_ids_after_add
            )
        ]

        pair_tuples = [(rel.finding_a_id, rel.finding_b_id) for rel in final_question_relationships]
        duplicate_free = len(pair_tuples) == len(set(pair_tuples))

        # ---------------------------------------------------------
        # 10. Final verdict
        # ---------------------------------------------------------

        first_run_ok = len(first_new) > 0 and len(first_new) <= 6
        third_run_reaches_new_pairs = len(new_pairs_with_new_finding) > 0
        third_run_respects_cap = len(new_comparisons_third_run) <= 6

        print()
        print("=" * 60)
        print("FINAL VERDICT")
        print("=" * 60)

        print(f"First run created comparisons: {first_run_ok}")
        print(f"Second run reused existing relationships correctly: {second_run_reuse_ok}")
        print(f"Canonical ordering correct: {canonical_ordering_ok}")
        print(f"No duplicate relationship rows: {duplicate_free}")
        print(f"Third run reached new pairs after reuse: {third_run_reaches_new_pairs}")
        print(f"Third run respected comparison cap: {third_run_respects_cap}")

        if (
            first_run_ok
            and second_run_reuse_ok
            and canonical_ordering_ok
            and duplicate_free
            and third_run_reaches_new_pairs
            and third_run_respects_cap
        ):
            print()
            print(
                "PASS: compare_findings_node successfully stores capped "
                "comparisons, uses canonical ordering, reuses existing "
                "relationships, avoids duplicates, and continues past "
                "reused pairs to reach new comparisons."
            )
        else:
            print()
            print(
                "FAIL: One or more comparison behaviors did not meet "
                "expectations. Check the output above."
            )

    finally:
        db.close()


if __name__ == "__main__":
    main()