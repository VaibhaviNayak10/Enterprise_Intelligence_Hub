
import pytest

from langgraph.checkpoint.memory import MemorySaver

from src.agents.graph import build_graph


def test_graph_compilation():

    checkpointer = MemorySaver()

    graph = build_graph(checkpointer)

    assert graph is not None

    assert graph.get_graph() is not None

    print("Graph compiled successfully.")

    print("\nGraph structure:")
    print(graph.get_graph().draw_ascii())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
