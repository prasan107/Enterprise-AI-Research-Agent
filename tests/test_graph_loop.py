"""
Deterministic test for the LangGraph question loop.

This test does NOT call Groq, Tavily, SQLite, or ChromaDB.

It replaces the real graph nodes with simple test nodes so we can verify
only the routing behavior:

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
  -> check_existing_knowledge
  -> ...
  -> END
"""

import os
import sys

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from langgraph.graph import StateGraph, START, END
from backend.research.graph import ResearchState


execution_log = []


def plan_research_node(state: ResearchState) -> dict:
    execution_log.append("plan_research")

    return {
        "research_questions": [
            {
                "id": 1,
                "sub_question": "Question one",
                "dimension": "test",
            },
            {
                "id": 2,
                "sub_question": "Question two",
                "dimension": "test",
            },
            {
                "id": 3,
                "sub_question": "Question three",
                "dimension": "test",
            },
        ],
        "current_question_index": 0,
        "errors": [],
    }


def check_existing_knowledge_node(state: ResearchState) -> dict:
    index = state["current_question_index"]
    execution_log.append(f"check_existing_knowledge_{index}")

    return {
        "coverage_sufficient": False
    }


def search_sources_node(state: ResearchState) -> dict:
    index = state["current_question_index"]
    execution_log.append(f"search_sources_{index}")

    return {}


def collect_sources_node(state: ResearchState) -> dict:
    index = state["current_question_index"]
    execution_log.append(f"collect_sources_{index}")

    return {}


def extract_findings_node(state: ResearchState) -> dict:
    index = state["current_question_index"]
    execution_log.append(f"extract_findings_{index}")

    return {}


def compare_findings_node(state: ResearchState) -> dict:
    index = state["current_question_index"]
    execution_log.append(f"compare_findings_{index}")

    return {}


def detect_contradictions_node(state: ResearchState) -> dict:
    index = state["current_question_index"]
    execution_log.append(f"detect_contradictions_{index}")

    return {}


def generate_conclusion_node(state: ResearchState) -> dict:
    index = state["current_question_index"]
    execution_log.append(f"generate_conclusion_{index}")

    return {}


def advance_to_next_question_node(state: ResearchState) -> dict:
    current_index = state["current_question_index"]

    execution_log.append(
        f"advance_to_next_question_{current_index}"
    )

    return {
        "current_question_index": current_index + 1
    }


def has_more_questions(state: ResearchState) -> str:
    current_index = state.get(
        "current_question_index",
        0,
    )

    questions = state.get(
        "research_questions",
        [],
    )

    if current_index + 1 < len(questions):
        return "advance_to_next_question"

    return "end"


def build_test_graph():
    graph = StateGraph(ResearchState)

    graph.add_node(
        "plan_research",
        plan_research_node,
    )

    graph.add_node(
        "check_existing_knowledge",
        check_existing_knowledge_node,
    )

    graph.add_node(
        "search_sources",
        search_sources_node,
    )

    graph.add_node(
        "collect_sources",
        collect_sources_node,
    )

    graph.add_node(
        "extract_findings",
        extract_findings_node,
    )

    graph.add_node(
        "compare_findings",
        compare_findings_node,
    )

    graph.add_node(
        "detect_contradictions",
        detect_contradictions_node,
    )

    graph.add_node(
        "generate_conclusion",
        generate_conclusion_node,
    )

    graph.add_node(
        "advance_to_next_question",
        advance_to_next_question_node,
    )

    graph.add_edge(
        START,
        "plan_research",
    )

    graph.add_edge(
        "plan_research",
        "check_existing_knowledge",
    )

    graph.add_edge(
        "check_existing_knowledge",
        "search_sources",
    )

    graph.add_edge(
        "search_sources",
        "collect_sources",
    )

    graph.add_edge(
        "collect_sources",
        "extract_findings",
    )

    graph.add_edge(
        "extract_findings",
        "compare_findings",
    )

    graph.add_edge(
        "compare_findings",
        "detect_contradictions",
    )

    graph.add_edge(
        "detect_contradictions",
        "generate_conclusion",
    )

    graph.add_conditional_edges(
        "generate_conclusion",
        has_more_questions,
        {
            "advance_to_next_question":
                "advance_to_next_question",
            "end": END,
        },
    )

    graph.add_edge(
        "advance_to_next_question",
        "check_existing_knowledge",
    )

    return graph.compile()


def main():
    print("=" * 70)
    print("TEST: LangGraph Question Loop")
    print("=" * 70)
    print()

    graph = build_test_graph()

    print("Running graph with 3 research questions...")
    print()

    result = graph.invoke({})

    print("=" * 70)
    print("EXECUTION LOG")
    print("=" * 70)

    for step_number, step in enumerate(
        execution_log,
        start=1,
    ):
        print(f"{step_number:02d}. {step}")

    print()
    print("=" * 70)
    print("VALIDATION")
    print("=" * 70)

    expected_question_indices = [0, 1, 2]

    conclusion_indices = []

    for step in execution_log:
        if step.startswith(
            "generate_conclusion_"
        ):
            index = int(
                step.replace(
                    "generate_conclusion_",
                    "",
                )
            )

            conclusion_indices.append(index)

    expected_conclusions = [
        0,
        1,
        2,
    ]

    looped_correctly = (
        conclusion_indices
        == expected_conclusions
    )

    advance_steps = [
        step
        for step in execution_log
        if step.startswith(
            "advance_to_next_question_"
        )
    ]

    expected_advances = [
        "advance_to_next_question_0",
        "advance_to_next_question_1",
    ]

    correct_advances = (
        advance_steps
        == expected_advances
    )

    ended_correctly = (
        result.get(
            "current_question_index"
        )
        == 2
    )

    all_passed = (
        looped_correctly
        and correct_advances
        and ended_correctly
    )

    print()
    print(
        f"Questions processed: "
        f"{conclusion_indices}"
    )

    print(
        f"Expected questions: "
        f"{expected_question_indices}"
    )

    print()

    print(
        f"All questions processed: "
        f"{looped_correctly}"
    )

    print(
        f"Correct loop advances: "
        f"{correct_advances}"
    )

    print(
        f"Graph ended on final question: "
        f"{ended_correctly}"
    )

    print()

    print("=" * 70)

    if all_passed:
        print("PASS")
        print()
        print(
            "The LangGraph loop correctly processed "
            "all 3 research questions."
        )

        print(
            "The graph advanced from question 0 -> 1 "
            "and question 1 -> 2."
        )

        print(
            "After question 2, the graph correctly "
            "reached END."
        )

    else:
        print("FAIL")
        print()
        print(
            "The loop did not follow the expected "
            "execution pattern."
        )

    print("=" * 70)


if __name__ == "__main__":
    main()