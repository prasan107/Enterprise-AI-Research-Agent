import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.research.graph import build_research_graph


def main():
    print("Building LangGraph...")

    graph = build_research_graph()

    initial_state = {
        "session_id": 1,
        "original_question": (
            "How is Generative AI transforming "
            "enterprise software development?"
        ),
        "errors": [],
    }

    print("Invoking LangGraph...")

    result = graph.invoke(initial_state)

    print("\nLangGraph result:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()