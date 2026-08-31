"""
End-to-end test for the complete Enterprise Research Agent pipeline.

Run:
    python -u tests/test_full_pipeline.py

This test runs the REAL compiled LangGraph pipeline:

    START
      -> plan_research
      -> check_existing_knowledge
      -> search_sources
      -> collect_sources
      -> extract_findings
      -> compare_findings
      -> detect_contradictions
      -> generate_conclusion
      -> advance_to_next_question
      -> ... loop for remaining questions
      -> END

It then verifies the data stored in SQLite:

    ResearchSession
        -> ResearchQuestion
            -> Finding
                -> Source

    ResearchQuestion
        -> FindingRelationship

    ResearchSession
        -> Conclusion
            -> ConclusionFinding
                -> Finding
                    -> Source

IMPORTANT:
This is a real integration test and may make real Tavily/Groq API calls.
"""

import os
import sys
import json
import time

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
from backend.db import models
from backend.research.graph import build_research_graph


def main():
    print("=" * 70)
    print("TEST: Full Enterprise Research Agent Pipeline")
    print("=" * 70)
    print()

    # Make sure database tables exist.
    init_db()

    db = SessionLocal()

    try:
        # ------------------------------------------------------------
        # 1. Create a real research session
        # ------------------------------------------------------------

        question = (
            "How is generative AI affecting software developer "
            "productivity, and what are the main risks?"
        )

        session = repositories.create_research_session(
            db,
            question=question,
        )

        print(f"Session ID: {session.id}")
        print(f"Question: {question}")
        print()

        # ------------------------------------------------------------
        # 2. Build the REAL compiled graph
        # ------------------------------------------------------------

        print("Building LangGraph...")
        graph = build_research_graph()

        print("Graph compiled successfully.")
        print()

        # ------------------------------------------------------------
        # 3. Run the REAL pipeline
        # ------------------------------------------------------------

        initial_state = {
            "session_id": session.id,
            "original_question": question,
            "research_questions": [],
            "current_question_index": 0,
            "existing_findings": [],
            "coverage_sufficient": False,
            "search_queries": [],
            "discovered_sources": [],
            "stored_source_ids": [],
            "extracted_findings": [],
            "relationships": [],
            "contradictions": [],
            "contradictions_flagged": False,
            "conclusions": [],
            "errors": [],
        }

        print("=" * 70)
        print("RUNNING REAL PIPELINE")
        print("=" * 70)
        print()

        start_time = time.time()

        try:
            result = graph.invoke(initial_state)
        except Exception as exc:
            print()
            print("=" * 70)
            print("FAIL: GRAPH EXECUTION CRASHED")
            print("=" * 70)
            print(f"{type(exc).__name__}: {exc}")
            raise

        elapsed = time.time() - start_time

        print()
        print("=" * 70)
        print("GRAPH EXECUTION COMPLETE")
        print("=" * 70)
        print(f"Execution time: {elapsed:.2f} seconds")
        print()

        print("--- FINAL STATE ---")

        # Print a compact version instead of potentially huge raw data.
        final_state_summary = {
            "session_id": result.get("session_id"),
            "original_question": result.get("original_question"),
            "research_question_count": len(
                result.get("research_questions", [])
            ),
            "current_question_index": result.get(
                "current_question_index"
            ),
            "stored_source_count": len(
                result.get("stored_source_ids", [])
            ),
            "extracted_finding_count": len(
                result.get("extracted_findings", [])
            ),
            "relationship_count": len(
                result.get("relationships", [])
            ),
            "contradiction_count": len(
                result.get("contradictions", [])
            ),
            "conclusion_count": len(
                result.get("conclusions", [])
            ),
            "error_count": len(
                result.get("errors", [])
            ),
        }

        print(json.dumps(
            final_state_summary,
            indent=2,
            default=str,
        ))

        # ------------------------------------------------------------
        # 4. Verify research questions
        # ------------------------------------------------------------

        print()
        print("=" * 70)
        print("DATABASE VALIDATION")
        print("=" * 70)

        research_questions = (
            repositories.get_research_questions_for_session(
                db,
                session.id,
            )
        )

        print()
        print(
            f"Research questions stored: "
            f"{len(research_questions)}"
        )

        for rq in research_questions:
            print(
                f"  ID={rq.id} | "
                f"Dimension={rq.dimension} | "
                f"Question={rq.sub_question}"
            )

        questions_created_ok = len(research_questions) > 0

        # ------------------------------------------------------------
        # 5. Verify findings and source traceability
        # ------------------------------------------------------------

        all_findings = []
        all_source_ids = set()

        print()
        print("Findings by research question:")

        for rq in research_questions:
            findings = (
                repositories.get_findings_for_question(
                    db,
                    rq.id,
                )
            )

            print(
                f"  Research Question {rq.id}: "
                f"{len(findings)} findings"
            )

            for finding in findings:
                all_findings.append(finding)
                all_source_ids.add(finding.source_id)

                print(
                    f"    Finding ID={finding.id} | "
                    f"Source ID={finding.source_id}"
                )
                print(
                    f"      Claim: {finding.claim}"
                )

        findings_created_ok = len(all_findings) > 0

        # Verify every finding points to a real source.
        valid_source_links = True

        for finding in all_findings:
            source = repositories.get_source(
                db,
                finding.source_id,
            )

            if source is None:
                valid_source_links = False

                print(
                    f"ERROR: Finding {finding.id} "
                    f"references missing source "
                    f"{finding.source_id}"
                )

        print()
        print(
            f"Total findings stored: "
            f"{len(all_findings)}"
        )
        print(
            f"Unique sources referenced by findings: "
            f"{len(all_source_ids)}"
        )

        # ------------------------------------------------------------
        # 6. Verify relationships
        # ------------------------------------------------------------

        all_finding_ids = {
            finding.id
            for finding in all_findings
        }

        relationships = []

        if all_finding_ids:
            relationships = (
                repositories.get_relationships_for_findings(
                    db,
                    list(all_finding_ids),
                )
            )

        print()
        print(
            f"Relationships stored: "
            f"{len(relationships)}"
        )

        canonical_order_ok = True
        valid_relationship_links = True

        relationship_pairs = set()
        duplicate_relationship_found = False

        for rel in relationships:
            print(
                f"  Relationship ID={rel.id} | "
                f"{rel.finding_a_id} -> "
                f"{rel.finding_b_id} | "
                f"{rel.relationship_type}"
            )

            # Canonical ordering check.
            if rel.finding_a_id >= rel.finding_b_id:
                canonical_order_ok = False

            # Both findings should exist.
            if (
                rel.finding_a_id not in all_finding_ids
                or rel.finding_b_id not in all_finding_ids
            ):
                valid_relationship_links = False

            pair = (
                rel.finding_a_id,
                rel.finding_b_id,
            )

            if pair in relationship_pairs:
                duplicate_relationship_found = True

            relationship_pairs.add(pair)

        no_duplicate_relationships = (
            not duplicate_relationship_found
        )

        # Relationships are only possible when enough findings exist.
        if len(all_findings) >= 2:
            relationships_ok = len(relationships) > 0
        else:
            relationships_ok = True

        # ------------------------------------------------------------
        # 7. Verify contradictions
        # ------------------------------------------------------------

        contradictions = [
            rel
            for rel in relationships
            if rel.relationship_type == "contradicts"
        ]

        print()
        print(
            f"Contradictions stored: "
            f"{len(contradictions)}"
        )

        for rel in contradictions:
            print(
                f"  Relationship ID={rel.id} | "
                f"Findings "
                f"{rel.finding_a_id} and "
                f"{rel.finding_b_id}"
            )

        # ------------------------------------------------------------
        # 8. Verify conclusions and traceability
        # ------------------------------------------------------------

        conclusions = (
            repositories.get_conclusions_for_session(
                db,
                session.id,
            )
        )

        print()
        print(
            f"Conclusions stored: "
            f"{len(conclusions)}"
        )

        conclusions_have_findings = True
        valid_conclusion_finding_links = True

        for conclusion in conclusions:
            print()
            print(
                f"  Conclusion ID={conclusion.id}"
            )
            print(
                f"  Research Question ID="
                f"{conclusion.research_question_id}"
            )
            print(
                f"  Contradictions flagged="
                f"{conclusion.contradictions_flagged}"
            )
            print(
                f"  Summary: {conclusion.summary}"
            )

            conclusion_findings = (
                db.query(models.ConclusionFinding)
                .filter(
                    models.ConclusionFinding.conclusion_id
                    == conclusion.id
                )
                .all()
            )

            print(
                f"  Linked findings: "
                f"{len(conclusion_findings)}"
            )

            if not conclusion_findings:
                conclusions_have_findings = False

            for cf in conclusion_findings:
                finding = (
                    db.query(models.Finding)
                    .filter(
                        models.Finding.id
                        == cf.finding_id
                    )
                    .first()
                )

                if finding is None:
                    valid_conclusion_finding_links = False
                    print(
                        f"ERROR: Conclusion {conclusion.id} "
                        f"references missing finding "
                        f"{cf.finding_id}"
                    )

        conclusions_created_ok = len(conclusions) > 0

        # ------------------------------------------------------------
        # 9. Check errors from the graph
        # ------------------------------------------------------------

        pipeline_errors = result.get("errors", [])

        print()
        print(
            f"Pipeline errors reported: "
            f"{len(pipeline_errors)}"
        )

        if pipeline_errors:
            for error in pipeline_errors:
                print(
                    f"  Node: {error.get('node')}"
                )
                print(
                    f"  Message: {error.get('message')}"
                )
                print()

        # ------------------------------------------------------------
        # 10. Final validation
        # ------------------------------------------------------------

        print()
        print("=" * 70)
        print("FINAL VALIDATION")
        print("=" * 70)

        checks = {
            "Research questions created": (
                questions_created_ok
            ),
            "Findings created": (
                findings_created_ok
            ),
            "Every finding links to a valid source": (
                valid_source_links
            ),
            "Relationships created when applicable": (
                relationships_ok
            ),
            "Relationship canonical ordering": (
                canonical_order_ok
            ),
            "Relationship finding links valid": (
                valid_relationship_links
            ),
            "No duplicate relationship pairs": (
                no_duplicate_relationships
            ),
            "Conclusions created": (
                conclusions_created_ok
            ),
            "Every conclusion has linked findings": (
                conclusions_have_findings
            ),
            "Conclusion finding links valid": (
                valid_conclusion_finding_links
            ),
        }

        for name, passed in checks.items():
            status = "PASS" if passed else "FAIL"
            print(f"{status}: {name}")

        overall_pass = all(checks.values())

        print()
        print("=" * 70)

        if overall_pass:
            print("PASS: FULL PIPELINE COMPLETED SUCCESSFULLY")
            print("=" * 70)
            print()
            print(
                "The complete Enterprise Research Agent pipeline "
                "worked end-to-end."
            )
            print()
            print(
                "Verified architecture:"
            )
            print()
            print(
                "ResearchSession"
            )
            print(
                "  -> ResearchQuestion"
            )
            print(
                "      -> Finding"
            )
            print(
                "          -> Source"
            )
            print()
            print(
                "Finding -> FindingRelationship"
            )
            print()
            print(
                "Conclusion"
            )
            print(
                "  -> ConclusionFinding"
            )
            print(
                "      -> Finding"
            )
            print(
                "          -> Source"
            )

        else:
            print("FAIL: ONE OR MORE PIPELINE CHECKS FAILED")
            print("=" * 70)
            print()
            print(
                "Check the failed validation items above. "
                "The graph may have completed, but the stored "
                "data did not satisfy all expected invariants."
            )

    finally:
        db.close()


if __name__ == "__main__":
    main()