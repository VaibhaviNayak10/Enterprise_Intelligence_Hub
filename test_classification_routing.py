
from src.agents.nodes.classification_node import classification_node
from src.agents.graph import route_query


def test_classification():
    test_cases = [
        ("What is the annual leave policy?", "knowledge"),
        ("Explain the employee handbook", "knowledge"),
        ("What is the probation period?", "knowledge"),
        ("What are the company working hours?", "knowledge"),
        ("What is my leave balance?", "enterprise"),
        ("Check leave balance", "enterprise"),
        ("Reject leave request 12345", "enterprise"),
        ("Approve leave request 12345", "enterprise"),
        ("What is my reimbursement status?", "enterprise"),
    ]

    for question, expected in test_cases:
        state = {"question": question}
        result = classification_node(state)

        assert result["query_type"] == expected, (
            f"Failed: {question} | "
            f"Expected: {expected} | "
            f"Got: {result['query_type']}"
        )

        print(f"PASS: {question} -> {expected}")


def test_graph_routing():
    assert route_query({"query_type": "knowledge"}) == "rag"
    assert route_query({"query_type": "enterprise"}) == "mcp"
    assert route_query({"query_type": "unknown"}) == "response"

    assert route_query({
        "query_type": "knowledge",
        "error": "Test error"
    }) == "response"

    print("All graph routing tests passed.")


if __name__ == "__main__":
    test_classification()
    test_graph_routing()

    print("\nAll classification and routing tests passed.")
