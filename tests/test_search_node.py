import json
import os
import sys

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

from backend.research.graph import search_sources_node


def main():
    state = {
        "research_questions": [
            {
                "sub_question": "How does GenAI affect developer productivity?",
                "dimension": "productivity",
            }
        ],
        "current_question_index": 0,
        "errors": [],
    }

    print("Running search_sources directly...")

    result = search_sources_node(state)

    print("\nSearch queries:")
    print(json.dumps(result["search_queries"], indent=2))

    print(f"\nSources discovered: {len(result['discovered_sources'])}")

    for index, source in enumerate(
        result["discovered_sources"],
        start=1,
    ):
        print(f"\nSource {index}:")
        print("Title:", source["title"])
        print("URL:", source["url"])
        print("Content:", source["content"][:200])

    print("\nErrors:")
    print(json.dumps(result["errors"], indent=2))


if __name__ == "__main__":
    main()