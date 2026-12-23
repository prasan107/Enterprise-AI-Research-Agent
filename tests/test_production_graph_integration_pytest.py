
from backend.research import graph


def test_production_graph_routes_through_reuse_and_search(monkeypatch):
    execution_log = []

    def plan_node(state):
        execution_log.append("plan_research")
        return {
            "research_questions": [
                {"id": 1, "sub_question": "Question 1"},
                {"id": 2, "sub_question": "Question 2"},
                {"id": 3, "sub_question": "Question 3"},
            ],
            "current_question_index": 0,
            "errors": [],
        }

    def knowledge_node(state):
        index = state["current_question_index"]
        execution_log.append(f"knowledge_{index}")

        # Question 0 and 2 use existing knowledge.
        # Question 1 requires fresh source research.
        return {"coverage_sufficient": index in (0, 2)}

    def make_node(name):
        def node(state):
            index = state["current_question_index"]
            execution_log.append(f"{name}_{index}")
            return {}
        return node

    # Replace production node implementations before building the graph.
    # The actual production graph edges and routing functions remain intact.
    monkeypatch.setattr(graph, "plan_research_node", plan_node)
    monkeypatch.setattr(graph, "check_existing_knowledge_node", knowledge_node)

    monkeypatch.setattr(
        graph, "reuse_existing_findings_node",
        make_node("reuse"),
    )
    monkeypatch.setattr(
        graph, "search_sources_node",
        make_node("search"),
    )
    monkeypatch.setattr(
        graph, "collect_sources_node",
        make_node("collect"),
    )
    monkeypatch.setattr(
        graph, "extract_findings_node",
        make_node("extract"),
    )
    monkeypatch.setattr(
        graph, "compare_findings_node",
        make_node("compare"),
    )
    monkeypatch.setattr(
        graph, "detect_contradictions_node",
        make_node("detect"),
    )
    monkeypatch.setattr(
        graph, "generate_conclusion_node",
        make_node("conclude"),
    )

    # Build the actual production graph with safe test nodes.
    compiled_graph = graph.build_research_graph()

    result = compiled_graph.invoke({})

    expected_log = [
        "plan_research",

        "knowledge_0",
        "reuse_0",
        "compare_0",
        "detect_0",
        "conclude_0",

        "knowledge_1",
        "search_1",
        "collect_1",
        "extract_1",
        "compare_1",
        "detect_1",
        "conclude_1",

        "knowledge_2",
        "reuse_2",
        "compare_2",
        "detect_2",
        "conclude_2",
    ]

    assert execution_log == expected_log
    assert result["current_question_index"] == 2
