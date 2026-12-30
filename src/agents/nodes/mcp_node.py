
import json
import logging
import re

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

from llm import generate_chat_response
from src.agents.state import AgentState


logger = logging.getLogger(__name__)


# --------------------------------------------------
# MCP Server Configuration
# --------------------------------------------------

SERVER_PARAMS = StdioServerParameters(
    command="python",
    args=["-m", "src.mcp_servers.enterprise_server"]
)


# --------------------------------------------------
# Tool Security Configuration
# --------------------------------------------------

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


REQUEST_LEAVE_ARGUMENTS = {
    "leave_type",
    "days"
}


# --------------------------------------------------
# MCP Schema Helpers
# --------------------------------------------------

def get_tool_schema(tool):
    """Support both MCP SDK schema naming conventions."""

    schema = getattr(tool, "inputSchema", None)

    if schema is None:
        schema = getattr(tool, "input_schema", None)

    return schema or {}


def sanitize_tool_schema(tool):
    """
    Remove trusted execution arguments from the
    LLM-visible schema.
    """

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

    # Prevent additional unsupported fields.
    schema["additionalProperties"] = False

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema
        }
    }


# --------------------------------------------------
# Leave Request Grounding Validation
# --------------------------------------------------

def validate_leave_details_from_question(
    question: str,
    arguments: dict
):
    """
    Ensure leave type and number of days are supported
    by the employee's original message.

    Prevents the LLM from inventing leave details.
    """

    question_lower = question.lower()

    # --------------------------------------------------
    # Detect Explicit Leave Type
    # --------------------------------------------------

    mentioned_leave_type = None

    if re.search(r"\bannual\b", question_lower):
        mentioned_leave_type = "annual"

    elif re.search(r"\bcasual\b", question_lower):
        mentioned_leave_type = "casual"

    # --------------------------------------------------
    # Detect Explicit Number of Days
    # --------------------------------------------------

    number_words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10
    }

    day_match = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s*days?\b",
        question_lower
    )

    mentioned_days = None

    if day_match:
        raw_days = day_match.group(1)

        mentioned_days = (
            int(raw_days)
            if raw_days.isdigit()
            else number_words[raw_days]
        )

    # --------------------------------------------------
    # Identify Missing Details
    # --------------------------------------------------

    missing_details = []

    if mentioned_leave_type is None:
        missing_details.append(
            "leave type (annual or casual)"
        )

    if mentioned_days is None:
        missing_details.append(
            "number of leave days"
        )

    if missing_details:

        return (
            False,
            "Before submitting your leave request, please specify "
            + " and ".join(missing_details)
            + "."
        )

    # --------------------------------------------------
    # Verify Model Arguments Against Original Message
    # --------------------------------------------------

    supplied_leave_type = arguments.get("leave_type")
    supplied_days = arguments.get("days")

    if (
        not isinstance(supplied_leave_type, str)
        or supplied_leave_type.strip().lower()
        != mentioned_leave_type
    ):

        return (
            False,
            "I couldn't reliably identify your requested leave type. "
            "Please confirm whether you want annual or casual leave."
        )

    if (
        isinstance(supplied_days, bool)
        or not isinstance(supplied_days, int)
        or supplied_days != mentioned_days
    ):

        return (
            False,
            "I couldn't reliably identify the number of leave days. "
            "Please specify the exact number of days."
        )

    return True, None


# --------------------------------------------------
# MCP Argument Validation
# --------------------------------------------------

def validate_tool_arguments(
    tool_name,
    arguments,
    schema
):
    """
    Validate model-generated arguments against
    the actual MCP tool schema.
    """

    if not isinstance(arguments, dict):

        return (
            False,
            "Invalid MCP tool arguments."
        )

    properties = schema.get("properties", {})
    allowed_arguments = set(properties.keys())

    unexpected = set(arguments.keys()) - allowed_arguments

    if unexpected:

        return (
            False,
            f"Unsupported arguments for {tool_name}: "
            f"{sorted(unexpected)}"
        )

    required = set(schema.get("required", []))

    missing = required - set(arguments.keys())

    if missing:

        return (
            False,
            f"Missing required arguments for {tool_name}: "
            f"{sorted(missing)}"
        )

    # --------------------------------------------------
    # Leave-Specific Validation
    # --------------------------------------------------

    if tool_name == "request_leave":

        if set(arguments.keys()) - REQUEST_LEAVE_ARGUMENTS:

            return (
                False,
                "Leave submission accepts only leave_type and days."
            )

        leave_type = arguments.get("leave_type")

        if not isinstance(leave_type, str):

            return (
                False,
                "Leave type must be a string."
            )

        if leave_type.strip().lower() not in (
            "annual",
            "casual"
        ):

            return (
                False,
                "Leave type must be annual or casual."
            )

        days = arguments.get("days")

        if (
            isinstance(days, bool)
            or not isinstance(days, int)
            or days <= 0
        ):

            return (
                False,
                "Leave days must be a positive integer."
            )

    return True, None


# --------------------------------------------------
# MCP Tool Selection Node
# --------------------------------------------------

async def mcp_node(state: AgentState) -> dict:
    """Select an MCP tool without executing it."""

    question = state["question"]

    try:

        async with stdio_client(SERVER_PARAMS) as (read, write):

            async with ClientSession(read, write) as session:

                await session.initialize()

                response = await session.list_tools()

                # --------------------------------------------------
                # Filter Available Tools
                # --------------------------------------------------

                available_tools = [
                    tool
                    for tool in response.tools
                    if tool.name not in EXCLUDED_TOOLS
                ]

                allowed_names = {
                    tool.name
                    for tool in available_tools
                }

                tool_schemas = {
                    tool.name: get_tool_schema(tool)
                    for tool in available_tools
                }

                ollama_tools = [
                    sanitize_tool_schema(tool)
                    for tool in available_tools
                ]

                logger.info(
                    "Tools supplied to Ollama: %s",
                    json.dumps(
                        ollama_tools,
                        indent=2
                    )
                )

                # --------------------------------------------------
                # System Instructions
                # --------------------------------------------------

                system_prompt = (
                    "You are an enterprise MCP tool-selection agent.\n\n"

                    "Select exactly one appropriate MCP tool for "
                    "the user's request.\n\n"

                    "GENERAL RULES:\n"
                    "1. Only select tools supplied in the tool schema.\n"
                    "2. Only provide arguments defined in that schema.\n"
                    "3. Never invent unsupported arguments.\n"
                    "4. Never generate employee IDs or session tokens.\n"
                    "5. Never generate confirmation values.\n"
                    "6. Never select administrator-only operations.\n"
                    "7. Do not execute tools yourself.\n\n"

                    "LEAVE SUBMISSION RULES:\n"
                    "The request_leave tool accepts exactly two "
                    "model-generated arguments:\n"
                    "- leave_type: annual or casual\n"
                    "- days: positive integer\n\n"

                    "Do not provide start_date, end_date, reason, "
                    "employee_id, session_token or confirmed.\n\n"

                    "If the employee has not specified the leave type "
                    "or number of days, ask for the missing information "
                    "instead of inventing values.\n\n"

                    "Do not assume employee confirmation. The application "
                    "handles explicit confirmation separately.\n\n"

                    "ADMINISTRATOR OPERATIONS:\n"
                    "Never select administrator approval, rejection "
                    "or administrator authentication tools.\n\n"

                    "If no appropriate tool can be selected, "
                    "respond normally."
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

                # --------------------------------------------------
                # Ollama Tool Selection
                # --------------------------------------------------

                result = generate_chat_response(
                    messages,
                    tools=ollama_tools
                )

                logger.info(
                    "Ollama MCP response: %s",
                    json.dumps(
                        result,
                        indent=2
                    )
                )

                message = result

                tool_calls = message.get(
                    "tool_calls",
                    []
                )

                # --------------------------------------------------
                # No Tool Selected
                # --------------------------------------------------

                if not tool_calls:

                    logger.info(
                        "Ollama did not select an MCP tool."
                    )

                    return {
                        "response": message.get(
                            "content",
                            "No suitable enterprise operation was selected."
                        ),
                        "execution_status": "mcp_no_tool_selected"
                    }

                # --------------------------------------------------
                # Enforce Single Tool Execution
                # --------------------------------------------------

                if len(tool_calls) != 1:

                    return {
                        "error": (
                            "Multiple MCP tool calls are not supported."
                        ),
                        "execution_status": "failed"
                    }

                function = tool_calls[0].get(
                    "function",
                    {}
                )

                tool_name = function.get("name")
                arguments = function.get("arguments", {})

                # --------------------------------------------------
                # Verify Selected Tool
                # --------------------------------------------------

                if tool_name not in allowed_names:

                    return {
                        "error": (
                            "The selected MCP tool is not permitted."
                        ),
                        "execution_status": "failed"
                    }

                # --------------------------------------------------
                # Parse Arguments
                # --------------------------------------------------

                if isinstance(arguments, str):
                    arguments = json.loads(arguments)

                if not isinstance(arguments, dict):

                    return {
                        "error": "Invalid MCP tool arguments.",
                        "execution_status": "failed"
                    }

                # --------------------------------------------------
                # Reject Protected Arguments
                # --------------------------------------------------

                if INJECTED_ARGUMENTS.intersection(arguments):

                    logger.warning(
                        "Ollama supplied protected MCP arguments."
                    )

                    return {
                        "error": (
                            "The model supplied protected arguments."
                        ),
                        "execution_status": "failed"
                    }

                # --------------------------------------------------
                # Validate Leave Details Against User Message
                # --------------------------------------------------

                if tool_name == "request_leave":

                    details_valid, details_message = (
                        validate_leave_details_from_question(
                            question=question,
                            arguments=arguments
                        )
                    )

                    if not details_valid:

                        logger.info(
                            "Leave request requires clarification: %s",
                            details_message
                        )

                        return {
                            "response": details_message,
                            "execution_status": "mcp_no_tool_selected"
                        }

                # --------------------------------------------------
                # Validate Against Actual MCP Schema
                # --------------------------------------------------

                valid, validation_error = validate_tool_arguments(
                    tool_name,
                    arguments,
                    tool_schemas[tool_name]
                )

                if not valid:

                    logger.warning(
                        "MCP argument validation failed: %s",
                        validation_error
                    )

                    return {
                        "error": validation_error,
                        "execution_status": "failed"
                    }

                logger.info(
                    "Selected MCP tool: %s",
                    tool_name
                )

                logger.info(
                    "Validated MCP arguments: %s",
                    arguments
                )

                # --------------------------------------------------
                # Return Tool Selection
                # --------------------------------------------------

                return {
                    "pending_tool_name": tool_name,
                    "pending_tool_arguments": arguments,
                    "requires_approval": tool_name == "request_leave",
                    "execution_status": "mcp_tool_selected"
                }

    except Exception as error:

        logger.exception(
            "MCP tool selection failed."
        )

        return {
            "error": f"MCP tool selection failed: {error}",
            "execution_status": "failed"
        }
