
import asyncio
import pytest

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

from src.mcp_servers.employee_auth import (
    load_credentials,
    _issue_token
)

from src.mcp_servers.employee_data import load_employee_data

from src.agents.nodes.mcp_node import sanitize_tool_schema


SERVER_PARAMS = StdioServerParameters(
    command="python",
    args=["-m", "src.mcp_servers.enterprise_server"]
)


def extract_text(result):
    return "\n".join(
        item.text
        for item in result.content
        if hasattr(item, "text")
    )


def test_actual_mcp_server_authorization():
    async def run_test():

        credentials = load_credentials()
        employees = load_employee_data()

        # Select an active employee whose temporary password
        # has already been changed.
        employee_id = next(
            (
                emp_id
                for emp_id, record in credentials.items()
                if record["active"]
                and not record["must_change_password"]
                and emp_id in employees
            ),
            None
        )

        if employee_id is None:
            pytest.skip(
                "No active employee with a completed password change."
            )

        token = _issue_token(employee_id)

        other_employee_id = next(
            (
                emp_id
                for emp_id in employees
                if emp_id != employee_id
            ),
            "EMP999"
        )

        async with stdio_client(SERVER_PARAMS) as (read, write):

            async with ClientSession(read, write) as session:

                await session.initialize()

                # 1. Verify MCP server starts and exposes tools.
                response = await session.list_tools()

                tool_names = {
                    tool.name for tool in response.tools
                }

                assert "check_leave_balance" in tool_names
                assert "get_employee_information" in tool_names
                assert "request_leave" in tool_names

                # 2. Unauthenticated access must fail.
                result = await session.call_tool(
                    "check_leave_balance",
                    arguments={
                        "employee_id": employee_id,
                        "session_token": ""
                    }
                )

                assert "Unauthorized" in extract_text(result)

                # 3. Authenticated employee can access own balance.
                result = await session.call_tool(
                    "check_leave_balance",
                    arguments={
                        "employee_id": employee_id,
                        "session_token": token
                    }
                )

                output = extract_text(result)

                assert "Unauthorized" not in output
                assert employees[employee_id]["name"] in output

                # 4. Authenticated employee can access own profile.
                result = await session.call_tool(
                    "get_employee_information",
                    arguments={
                        "employee_id": employee_id,
                        "session_token": token
                    }
                )

                output = extract_text(result)

                assert "Unauthorized" not in output
                assert employee_id in output

                # 5. Cross-employee access must fail.
                result = await session.call_tool(
                    "get_employee_information",
                    arguments={
                        "employee_id": other_employee_id,
                        "session_token": token
                    }
                )

                assert "Unauthorized" in extract_text(result)

                # 6. Cross-employee leave balance access must fail.
                result = await session.call_tool(
                    "check_leave_balance",
                    arguments={
                        "employee_id": other_employee_id,
                        "session_token": token
                    }
                )

                assert "Unauthorized" in extract_text(result)

    asyncio.run(run_test())


def test_llm_schema_does_not_expose_session_token():
    from mcp.types import Tool

    tool = Tool(
        name="check_leave_balance",
        description="Check leave balance",
        inputSchema={
            "type": "object",
            "properties": {
                "employee_id": {"type": "string"},
                "session_token": {"type": "string"}
            },
            "required": ["employee_id", "session_token"]
        }
    )

    result = sanitize_tool_schema(tool)

    schema = result["function"]["parameters"]

    assert "session_token" not in schema["properties"]
    assert "employee_id" not in schema["properties"]
