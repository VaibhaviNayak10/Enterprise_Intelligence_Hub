
import logging

from mcp import ClientSession
from mcp.client.stdio import stdio_client

from src.mcp_client.client import server_params


logger = logging.getLogger(__name__)


class AdminMCPError(Exception):
    """Raised when an administrator MCP operation fails."""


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
    ).strip()


def is_mcp_error_response(result_text):
    """
    Detect textual errors returned by MCP tools.

    Some MCP tools return error messages as ordinary text
    instead of setting the MCP isError flag.
    """

    if not result_text:
        return False

    error_prefixes = (
        "error:",
        "unauthorized:",
        "authentication failed:",
        "permission denied:",
        "access denied:",
    )

    normalized = result_text.strip().lower()

    return normalized.startswith(error_prefixes)


async def call_admin_mcp_tool(
    tool_name: str,
    arguments: dict,
    admin_session_token: str
) -> str:
    """
    Execute an administrator MCP tool using a verified session token.

    The token is injected by the API service, never supplied by
    the client or an LLM.
    """

    if not admin_session_token:
        raise AdminMCPError(
            "Administrator session token is missing."
        )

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
                    None
                )

                if selected_tool is None:
                    raise AdminMCPError(
                        f"Administrator MCP tool not found: {tool_name}"
                    )

                schema = get_tool_schema(selected_tool)

                properties = schema.get("properties", {})
                allowed_arguments = set(properties.keys())

                if "admin_session_token" not in allowed_arguments:
                    raise AdminMCPError(
                        "Administrator token authentication is not "
                        "supported by the selected MCP tool."
                    )

                unexpected = set(arguments.keys()) - allowed_arguments

                if unexpected:
                    raise AdminMCPError(
                        f"Unexpected MCP arguments: {unexpected}"
                    )

                execution_arguments = dict(arguments)

                execution_arguments["admin_session_token"] = (
                    admin_session_token
                )

                logger.info(
                    "Executing administrator MCP tool: %s",
                    tool_name
                )

                result = await session.call_tool(
                    name=tool_name,
                    arguments=execution_arguments
                )

                result_text = get_result_content(result)

                if get_result_is_error(result):
                    raise AdminMCPError(
                        result_text
                        or "Administrator MCP tool execution failed."
                    )

                if is_mcp_error_response(result_text):
                    raise AdminMCPError(result_text)

                logger.info(
                    "Administrator MCP tool completed: %s",
                    tool_name
                )

                return (
                    result_text
                    or "MCP tool completed without a text result."
                )

    except AdminMCPError:
        raise

    except Exception as exc:
        logger.exception(
            "Administrator MCP execution failed: %s",
            tool_name
        )

        raise AdminMCPError(
            "Unable to communicate with the administrator MCP service."
        ) from exc


async def get_pending_leave_requests(
    admin_session_token: str
) -> str:
    """Retrieve all pending leave requests."""

    return await call_admin_mcp_tool(
        tool_name="get_pending_leave_requests_admin_tool",
        arguments={},
        admin_session_token=admin_session_token
    )


async def process_admin_leave_request(
    request_id: str,
    decision: str,
    admin_session_token: str
) -> str:
    """Approve or reject a leave request."""

    return await call_admin_mcp_tool(
        tool_name="process_leave_request_tool",
        arguments={
            "request_id": request_id,
            "decision": decision,
            "confirmed": True
        },
        admin_session_token=admin_session_token
    )
