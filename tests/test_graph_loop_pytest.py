from test_graph_loop import build_test_graph, execution_log


def test_langgraph_processes_all_questions_in_correct_order():
    execution_log.clear()

    graph = build_test_graph()
    result = graph.invoke({})

    conclusion_indices = [
        int(step.replace("generate_conclusion_", ""))
        for step in execution_log
        if step.startswith("generate_conclusion_")
    ]

    advance_steps = [
        step
        for step in execution_log
        if step.startswith("advance_to_next_question_")
    ]

    assert conclusion_indices == [0, 1, 2]

    assert advance_steps == [
        "advance_to_next_question_0",
        "advance_to_next_question_1",
    ]

    assert result["current_question_index"] == 2
