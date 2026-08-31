"""
Manual verification script for Step 2 - run this on your own machine
where the embedding model can actually download.

    python tests/test_chroma_manual.py

Expected: the GitHub finding should be the TOP or near-top result for
the differently-worded productivity query, because real semantic
embeddings (unlike a hash-based fake) actually understand that
"developer productivity" and "coding tasks faster" are related.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.services.chroma_service import ChromaService

def main():
    svc = ChromaService()

    svc.add_finding(
        finding_id=101,
        claim="GitHub reported developers completed coding tasks 55% faster when using an AI coding assistant.",
        research_question_id=3, source_id=42, dimension="productivity"
    )
    svc.add_finding(
        finding_id=102,
        claim="A 2025 enterprise pilot reported limited productivity improvement from GenAI coding tools.",
        research_question_id=3, source_id=43, dimension="productivity"
    )
    svc.add_finding(
        finding_id=103,
        claim="Security researchers found AI-generated code introduced more vulnerabilities in 20% of samples.",
        research_question_id=4, source_id=44, dimension="security"
    )

    print(f"Total findings stored: {svc.count()}")
    print()

    query = "How does GenAI affect developer productivity?"
    results = svc.search_similar_findings(query)

    print(f'Search results for: "{query}"')
    if not results:
        print("  (no results returned - this means either nothing cleared the")
        print("   similarity threshold, or something is wrong with the collection")
        print("   configuration. This should NOT happen after the cosine-space fix.)")
    else:
        for r in results:
            print(f'  [similarity={r["similarity"]}] dimension={r["dimension"]!r}: {r["claim"]}')

    print()
    productivity_ids = {101, 102}
    top_ids = [r["finding_id"] for r in results]
    if results and set(top_ids[:2]) & productivity_ids:
        print("PASS: productivity findings (101/102) appear near the top of results.")
    else:
        print("FAIL (or inconclusive): productivity findings did not rank at the top. Check the output above.")

if __name__ == "__main__":
    main()