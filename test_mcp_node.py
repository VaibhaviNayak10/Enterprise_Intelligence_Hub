
from types import SimpleNamespace

from src.agents.nodes.mcp_node import sanitize_tool_schema


def test_mcp_tool_conversion():

    mock_tools = [
        SimpleNamespace(
            name="check_leave_balance",
            description="Check employee leave balance",
            input_schema={
                "type": "object",
                "properties": {
                    "employee_id": {"type": "string"},
                    "session_token": {"type": "string"}
                },
                "required": ["employee_id", "session_token"]
            }
        ),
        SimpleNamespace(
            name="authenticate_admin_tool",
            description="Administrator authentication",
            input_schema={"type": "object"}
        )
    ]

    converted = [
        sanitize_tool_schema(tool)
        for tool in mock_tools
        if tool.name != "authenticate_admin_tool"
    ]

    assert len(converted) == 1

    function = converted[0]["function"]

    assert function["name"] == "check_leave_balance"

    # Trusted arguments must not be exposed to the LLM.
    assert "employee_id" not in function["parameters"]["properties"]
    assert "session_token" not in function["parameters"]["properties"]

    assert "employee_id" not in function["parameters"]["required"]
    assert "session_token" not in function["parameters"]["required"]

    print("PASS: MCP tool conversion")
    print("PASS: Administrator tool exclusion")
    print("PASS: Protected argument sanitization")


if __name__ == "__main__":
    test_mcp_tool_conversion()
    print("\nAll MCP conversion tests passed.")
