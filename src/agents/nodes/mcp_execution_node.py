
import logging

from mcp import ClientSession
from mcp.client.stdio import stdio_client
from langgraph.runtime import Runtime

from src.mcp_client.client import server_params

logger = logging.getLogger(__name__)


def get_tool_schema(tool):
    """Support different MCP SDK schema naming conventions."""

    schema = getattr(tool, "inputSchema", None)

    if schema is None:
        schema = getattr(tool, "input_schema", None)

    return schema or {}


def get_result_is_error(result):
    """Support different MCP SDK result naming conventions."""

    is_error = getattr(result, "isError", None)

    if is_error is None:
        is_error = getattr(result, "is_error", False)

    return bool(is_error)


def get_result_content(result):
    """Extract readable text from an MCP tool result."""

    content = getattr(result, "content", None) or []

    return "\n".join(
        item.text
        for item in content
        if hasattr(item, "text")
    )


def get_employee_token(runtime):
    """Retrieve employee session token from LangGraph runtime."""

    if runtime is None:
        return None

    runtime_context = getattr(runtime, "context", None)

    if isinstance(runtime_context, dict):
        return runtime_context.get("employee_session_token")

    if runtime_context is not None:
        return getattr(
            runtime_context,
            "employee_session_token",
            None,
        )

    return None


async def mcp_execution_node(
    state,
    runtime: Runtime = None,
):
    """Execute the selected MCP tool."""

    tool_name = state.get("pending_tool_name")

    # IMPORTANT: Match the field returned by mcp_node.
    arguments = state.get("pending_tool_arguments") or {}

    if not tool_name:
        return {
            "execution_status": "failed",
            "error": "No MCP tool was selected.",
        }

    if not isinstance(arguments, dict):
        return {
            "execution_status": "failed",
            "error": "Invalid MCP tool arguments.",
        }

    employee_session_token = get_employee_token(runtime)

    if not employee_session_token:
        return {
            "execution_status": "failed",
            "error": "Employee session token is missing.",
        }

    if (
        tool_name == "request_leave"
        and state.get("approval_status") != "approved"
    ):
        return {
            "execution_status": "failed",
            "error": "Leave request submission was not approved.",
        }

    try:
        async with stdio_client(server_params) as (read, write):

            async with ClientSession(read, write) as session:

                await session.initialize()

                tools_response = await session.list_tools()

                selected_tool = next(
                    (
                        tool
                        for tool in tools_response.tools
                        if tool.name == tool_name
                    ),
                    None,
                )

                if selected_tool is None:
                    raise ValueError(
                        f"MCP tool not found: {tool_name}"
                    )

                schema = get_tool_schema(selected_tool)

                properties = schema.get("properties", {})
                allowed_arguments = set(properties.keys())

                unexpected = set(arguments.keys()) - allowed_arguments

                if unexpected:
                    raise ValueError(
                        f"Unexpected MCP arguments: {unexpected}"
                    )

                execution_arguments = dict(arguments)

                # Inject trusted employee authentication.
                if "session_token" in allowed_arguments:
                    execution_arguments["session_token"] = (
                        employee_session_token
                    )

                # Inject confirmation only after graph approval.
                if tool_name == "request_leave":
                    if "confirmed" in allowed_arguments:
                        execution_arguments["confirmed"] = True

                logger.info(
                    "Executing MCP tool: %s",
                    tool_name,
                )

                logger.info(
                    "MCP execution arguments: %s",
                    {
                        key: value
                        for key, value in execution_arguments.items()
                        if key != "session_token"
                    },
                )

                result = await session.call_tool(
                    name=tool_name,
                    arguments=execution_arguments,
                )

                if get_result_is_error(result):
                    raise RuntimeError(
                        get_result_content(result)
                        or "MCP tool execution failed."
                    )

                result_text = get_result_content(result)

                logger.info(
                    "MCP tool executed successfully: %s",
                    tool_name,
                )

                return {
                    "tool_results": result_text,
                    "execution_status": "mcp_executed",
                    "error": None,
                }

    except Exception as exc:
        logger.exception("MCP execution failed.")

        return {
            "execution_status": "failed",
            "error": str(exc),
        }
