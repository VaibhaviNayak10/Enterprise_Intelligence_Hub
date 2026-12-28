
from src.agents.graph import build_graph


def test_graph_compilation():
    graph = build_graph()

    assert graph is not None

    print("Graph compiled successfully.")

    print("\nGraph structure:")
    print(graph.get_graph().draw_ascii())


if __name__ == "__main__":
    test_graph_compilation()
