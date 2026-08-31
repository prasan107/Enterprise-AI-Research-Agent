import json
import os
import sys

# Add the project root to Python's import path.
sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

from backend.db.database import init_db
from backend.research.graph import collect_sources_node
from backend.db.database import SessionLocal
from backend.db import repositories


def main():
    init_db()
    # Use realistic sources from the search node.
    discovered_sources = [
        {
            "title": "MIT Generative AI Study",
            "url": "https://example.com/mit-genai-productivity",
            "publisher": "MIT Economics",
            "published_date": None,
            "content": (
                "A study found that generative AI code suggestions "
                "increased software developer productivity."
            ),
        },
        {
            "title": "Microsoft Developer Experience",
            "url": "https://example.com/microsoft-genai",
            "publisher": "Microsoft",
            "published_date": None,
            "content": (
                "Generative AI can reduce development time for "
                "certain software engineering tasks."
            ),
        },
        {
            "title": "Enterprise AI Case Study",
            "url": "https://example.com/enterprise-ai",
            "publisher": "Enterprise Research",
            "published_date": None,
            "content": (
                "An enterprise case study measured productivity "
                "changes after adopting AI coding tools."
            ),
    },
    ]

    state = {
        "session_id": 1,
        "discovered_sources": discovered_sources,
        "errors": [],
    }

    print("Running collect_sources_node...")
    result = collect_sources_node(state)

    print("\nFirst run:")
    print(json.dumps(result, indent=2))

    # Verify the rows actually exist in SQLite.
    db = SessionLocal()

    try:
        print("\nStored sources:")

        for source_id in result["stored_source_ids"]:
            source = repositories.get_source(db, source_id)

            print(
                f"  ID={source.id} | "
                f"title={source.title} | "
                f"url={source.url}"
            )

    finally:
        db.close()

    # Run the exact same sources again.
    print("\nRunning the same sources again...")
    result2 = collect_sources_node(state)

    print("\nSecond run:")
    print(json.dumps(result2, indent=2))

    if result["errors"]:
        print("\nFAIL: first run had errors. Sources were not stored correctly.")
        return

    if result2["errors"]:
        print("\nFAIL: second run had errors.")
        return

    if (
        result["stored_source_ids"]
        and result["stored_source_ids"] == result2["stored_source_ids"]
    ):
        print("\nPASS: existing URLs were reused; no duplicate sources created.")
    else:
        print("\nFAIL: source IDs changed or no sources were stored.")
    


if __name__ == "__main__":
    main()