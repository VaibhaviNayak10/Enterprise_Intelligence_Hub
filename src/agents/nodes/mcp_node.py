
import json
import logging

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

from llm import generate_chat_response
from src.agents.state import AgentState


logger = logging.getLogger(__name__)


SERVER_PARAMS = StdioServerParameters(
    command="python",
    args=["-m", "src.mcp_servers.enterprise_server"]
)


EXCLUDED_TOOLS = {
    "authenticate_admin_tool",
    "process_leave_request_tool",
    "get_pending_leave_requests_admin_tool"
}


INJECTED_ARGUMENTS = {
    "employee_id",
    "session_token",
    "confirmed"
}


def get_tool_schema(tool):
    """Support both MCP SDK schema naming conventions."""

    schema = getattr(tool, "inputSchema", None)

    if schema is None:
        schema = getattr(tool, "input_schema", None)

    return schema or {}


def sanitize_tool_schema(tool):
    """Remove trusted execution arguments from the LLM-visible schema."""

    schema = dict(get_tool_schema(tool))
    properties = dict(schema.get("properties", {}))

    for field in INJECTED_ARGUMENTS:
        properties.pop(field, None)

    required = [
        field
        for field in schema.get("required", [])
        if field not in INJECTED_ARGUMENTS
    ]

    schema["properties"] = properties
    schema["required"] = required

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema
        }
    }


async def mcp_node(state: AgentState) -> dict:
    """Select an MCP tool without executing it."""

    question = state["question"]

    try:
        async with stdio_client(SERVER_PARAMS) as (read, write):

            async with ClientSession(read, write) as session:

                await session.initialize()

                response = await session.list_tools()

                available_tools = [
                    tool
                    for tool in response.tools
                    if tool.name not in EXCLUDED_TOOLS
                ]

                allowed_names = {
                    tool.name
                    for tool in available_tools
                }

                ollama_tools = [
                    sanitize_tool_schema(tool)
                    for tool in available_tools
                ]

                logger.info(
                    "Tools supplied to Ollama: %s",
                    json.dumps(ollama_tools, indent=2)
                )

                system_prompt = (
                    "You are an enterprise MCP tool-selection agent.\n"
                    "Select the most appropriate tool for the user's request.\n"
                    "Only provide arguments required by the tool schema.\n"
                    "Never invent employee identities, session tokens, "
                    "authentication details, or confirmation values.\n"
                    "Do not execute tools yourself.\n"
                    "If no tool is appropriate, respond normally."
                )

                messages = [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": question
                    }
                ]

                result = generate_chat_response(
                    messages,
                    tools=ollama_tools
                )

                logger.info(
                    "Ollama MCP response: %s",
                    json.dumps(result, indent=2)
                )

                # generate_chat_response already returns result["message"].
                message = result
                tool_calls = message.get("tool_calls", [])

                if not tool_calls:
                    logger.warning(
                        "Ollama did not select an MCP tool. "
                        "Response content: %s",
                        message.get("content", "")
                    )

                    return {
                        "response": message.get(
                            "content",
                            "No suitable enterprise operation was selected."
                        ),
                        "execution_status": "mcp_no_tool_selected"
                    }

                if len(tool_calls) != 1:
                    return {
                        "error": "Multiple MCP tool calls are not supported.",
                        "execution_status": "failed"
                    }

                function = tool_calls[0].get("function", {})
                tool_name = function.get("name")
                arguments = function.get("arguments", {})

                if tool_name not in allowed_names:
                    return {
                        "error": "The selected MCP tool is not permitted.",
                        "execution_status": "failed"
                    }

                if isinstance(arguments, str):
                    arguments = json.loads(arguments)

                if not isinstance(arguments, dict):
                    return {
                        "error": "Invalid MCP tool arguments.",
                        "execution_status": "failed"
                    }

                if INJECTED_ARGUMENTS.intersection(arguments):
                    return {
                        "error": "The model supplied protected arguments.",
                        "execution_status": "failed"
                    }

                logger.info("Selected MCP tool: %s", tool_name)

                return {
                    "pending_tool_name": tool_name,
                    "pending_tool_arguments": arguments,
                    "requires_approval": tool_name == "request_leave",
                    "execution_status": "mcp_tool_selected"
                }

    except Exception as error:
        logger.exception("MCP tool selection failed.")

        return {
            "error": f"MCP tool selection failed: {error}",
            "execution_status": "failed"
        }
