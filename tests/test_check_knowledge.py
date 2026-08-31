import json
import os
import sys

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

from backend.research.graph import check_existing_knowledge_node


def main():
    state = {
        "session_id": 1,
        "original_question": (
            "How is Generative AI transforming "
            "enterprise software development?"
        ),
        "research_questions": [
            {
                "sub_question": "How does GenAI affect developer productivity?",
                "dimension": "productivity",
            }
        ],
        "current_question_index": 0,
        "errors": [],
    }

    print("Running check_existing_knowledge directly...")

    result = check_existing_knowledge_node(state)

    print("\nResult:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()