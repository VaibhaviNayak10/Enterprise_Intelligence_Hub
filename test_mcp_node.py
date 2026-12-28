
from types import SimpleNamespace

from src.agents.nodes.mcp_node import convert_mcp_tools


def test_mcp_tool_conversion():

    mock_tools = [
        SimpleNamespace(
            name="check_leave_balance",
            description="Check employee leave balance",
            input_schema={"type": "object"}
        ),
        SimpleNamespace(
            name="authenticate_admin_tool",
            description="Administrator authentication",
            input_schema={"type": "object"}
        )
    ]

    converted = convert_mcp_tools(mock_tools)

    assert len(converted) == 1

    assert (
        converted[0]["function"]["name"]
        == "check_leave_balance"
    )

    assert all(
        tool["function"]["name"] != "authenticate_admin_tool"
        for tool in converted
    )

    print("PASS: MCP tool conversion")
    print("PASS: Administrator authentication exclusion")


if __name__ == "__main__":

    test_mcp_tool_conversion()

    print("\nAll MCP conversion tests passed.")
