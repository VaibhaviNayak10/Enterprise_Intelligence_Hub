
from types import SimpleNamespace

from src.agents.nodes.mcp_node import (
    sanitize_tool_schema,
    INJECTED_ARGUMENTS
)


def test_schema_hides_employee_identity_and_token():
    tool = SimpleNamespace(
        name="check_leave_balance",
        description="Check leave balance",
        inputSchema={
            "type": "object",
            "properties": {
                "employee_id": {"type": "string"},
                "session_token": {"type": "string"},
                "query": {"type": "string"}
            },
            "required": [
                "employee_id",
                "session_token",
                "query"
            ]
        }
    )

    result = sanitize_tool_schema(tool)
    schema = result["function"]["parameters"]

    assert "employee_id" not in schema["properties"]
    assert "session_token" not in schema["properties"]
    assert "query" in schema["properties"]

    assert schema["required"] == ["query"]


def test_all_protected_arguments_are_hidden():
    assert INJECTED_ARGUMENTS == {
        "employee_id",
        "session_token",
        "confirmed"
    }


def test_non_sensitive_tool_arguments_are_preserved():
    tool = SimpleNamespace(
        name="calculate_reimbursement",
        description="Calculate reimbursement",
        inputSchema={
            "type": "object",
            "properties": {
                "amount": {"type": "number"},
                "category": {"type": "string"},
                "session_token": {"type": "string"}
            },
            "required": ["amount", "category", "session_token"]
        }
    )

    result = sanitize_tool_schema(tool)
    schema = result["function"]["parameters"]

    assert "amount" in schema["properties"]
    assert "category" in schema["properties"]
    assert "session_token" not in schema["properties"]
    assert schema["required"] == ["amount", "category"]
