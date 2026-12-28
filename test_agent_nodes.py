
from src.agents.nodes.classification_node import classification_node


def test_classification_node():

    test_cases = [
        {
            "question": "What is my annual leave balance?",
            "expected": "enterprise"
        },
        {
            "question": "What is the reimbursement policy?",
            "expected": "knowledge"
        },
        {
            "question": "Explain artificial intelligence.",
            "expected": "knowledge"
        },
        {
            "question": "What is my reimbursement status?",
            "expected": "enterprise"
        },
        {
            "question": "Submit a reimbursement request",
            "expected": "enterprise"
        }
    ]

    for case in test_cases:

        state = {
            "question": case["question"]
        }

        result = classification_node(state)

        assert result["query_type"] == case["expected"], (
            f"Failed for: {case['question']} | "
            f"Expected: {case['expected']} | "
            f"Got: {result['query_type']}"
        )

        print(
            f"PASS: {case['question']} -> "
            f"{result['query_type']}"
        )


if __name__ == "__main__":
    test_classification_node()
    print("All classification tests passed.")
