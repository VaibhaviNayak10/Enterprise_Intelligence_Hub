
from unittest.mock import patch

from src.agents.nodes.response_node import response_node


def test_knowledge_response():
    state = {
        "question": "What is the probation period?",
        "query_type": "knowledge",
        "compressed_context": (
            "New employees undergo a three-month probation period."
        ),
    }

    with patch(
        "src.agents.nodes.response_node.generate_response",
        return_value="The probation period is three months."
    ):
        result = response_node(state)

    assert result["response"] == "The probation period is three months."
    assert result["execution_status"] == "response_completed"


def test_empty_knowledge_context():
    state = {
        "question": "What is the probation period?",
        "query_type": "knowledge",
        "compressed_context": "",
    }

    result = response_node(state)

    assert "couldn't find sufficient information" in result["response"]
    assert result["execution_status"] == "response_completed"


def test_enterprise_response():
    state = {
        "question": "What is my leave balance?",
        "query_type": "enterprise",
        "tool_results": [
            {"leave_balance": "12 days"}
        ],
    }

    with patch(
        "src.agents.nodes.response_node.generate_response",
        return_value="Your remaining leave balance is 12 days."
    ):
        result = response_node(state)

    assert "12 days" in result["response"]
    assert result["execution_status"] == "response_completed"


def test_error_handling():
    state = {
        "question": "Test question",
        "query_type": "knowledge",
        "error": "RAG retrieval failed",
    }

    result = response_node(state)

    assert result["execution_status"] == "failed"
    assert "RAG retrieval failed" in result["response"]


if __name__ == "__main__":
    test_knowledge_response()
    test_empty_knowledge_context()
    test_enterprise_response()
    test_error_handling()

    print("All response node tests passed.")
